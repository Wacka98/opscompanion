"""The MCP server for the data tools (opscompanion/mcp_server.py): what it lists, that a
call returns what the agent's tool returns, errors, and both transports (stdio, and
Streamable HTTP behind the Bearer key), all on the test database."""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import httpx2
import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError

from opscompanion.storage import db
from opscompanion import mcp_server
from opscompanion.tools.data import DATA_TOOLS
from opscompanion.tools.tool_registry import DATA_TOOLS as REGISTERED_DATA_TOOLS, MEMORY_TOOLS

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
KEY = "test-mcp-key-" + "x" * 40
CALLS = {   # one call per tool, as an MCP client would send it
    "check_stock_risk": {"category": "beleza_saude"},
    "get_delivery_performance": {"state": "RJ"},
    "analyze_supplier_quality": {"min_orders": 1, "top_n": 5},
    "get_regional_demand": {"category": "beleza_saude"},
    "suggest_reorder": {"category": "beleza_saude"},
}


@pytest.fixture
def server(fixture_db_path):
    return mcp_server.build_server(db.make_engine(fixture_db_path))


def _run(coro):
    return asyncio.run(coro)


def _text(result):
    return result.content[0].text


# ---------- what it serves ----------
def test_lists_exactly_the_data_tools_with_the_agents_schemas(server):
    async def go():
        async with Client(server) as c:
            return (await c.list_tools()).tools
    tools = _run(go())
    assert {t.name for t in tools} == REGISTERED_DATA_TOOLS
    assert not {t.name for t in tools} & MEMORY_TOOLS
    agent = {t.name: convert_to_openai_tool(t)["function"] for t in DATA_TOOLS}
    for t in tools:
        assert t.input_schema == agent[t.name]["parameters"]
        assert t.description == agent[t.name]["description"]
        assert t.annotations.read_only_hint is True and t.annotations.destructive_hint is False


@pytest.mark.parametrize("name", sorted(CALLS))
def test_a_call_returns_what_the_agents_tool_returns(server, fixture_db, name):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(name, CALLS[name])
    result = _run(go())
    direct = next(t for t in DATA_TOOLS if t.name == name).invoke(CALLS[name])  # fixture_db is in effect
    assert not result.is_error
    assert _text(result) == direct
    assert json.loads(direct)   # a real result, not an empty string


# ---------- errors: reported, and the server keeps answering ----------
def test_errors_are_reported_and_the_server_keeps_answering(server):
    async def go():
        async with Client(server) as c:
            bad_type = await c.call_tool("analyze_supplier_quality", {"min_orders": "abc"})
            unknown = await c.call_tool("check_stock_risk", {"category": "nonexistent_xyz"})
            with pytest.raises(MCPError, match="Unknown tool: save_memory"):
                await c.call_tool("save_memory", {"fact": "not here"})
            after = await c.call_tool("get_delivery_performance", {"state": "RJ"})
            return bad_type, unknown, after
    bad_type, unknown, after = _run(go())
    assert bad_type.is_error and "min_orders" in _text(bad_type)
    assert not unknown.is_error and "No data found" in _text(unknown)   # what the agent would see
    assert not after.is_error


def test_refuses_to_start_without_a_key_or_a_database(fixture_db_path, capsys):
    assert mcp_server.main(["--db", "/no/such/olist.db"]) == 2
    with pytest.raises(ValueError, match="at least 32"):
        mcp_server.http_app(mcp_server.build_server(db.make_engine(fixture_db_path)), "short")
    env = {k: v for k, v in ENV.items() if k != "MCP_API_KEY"}
    out = subprocess.run([sys.executable, "-m", "opscompanion.mcp_server", "--http", "--db", fixture_db_path],
                         cwd="/", env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 2 and "MCP_API_KEY" in out.stderr


# ---------- stdio: how a desktop client starts it ----------
def test_stdio_subprocess(fixture_db_path):
    params = StdioServerParameters(command=sys.executable,
                                   args=["-m", "opscompanion.mcp_server", "--db", fixture_db_path],
                                   env=ENV, cwd=str(ROOT))

    async def go():
        async with Client(params) as c:
            names = [t.name for t in (await c.list_tools()).tools]
            return names, await c.call_tool("get_delivery_performance", {"state": "RJ"})
    names, result = _run(go())
    assert len(names) == 5 and not result.is_error and "seller_id" in _text(result)


# ---------- Streamable HTTP behind the Bearer key ----------
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def http_server(fixture_db_path):
    port = _free_port()
    proc = subprocess.Popen([sys.executable, "-m", "opscompanion.mcp_server", "--http", "--port", str(port),
                             "--db", fixture_db_path], cwd="/", env={**ENV, "MCP_API_KEY": KEY},
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            break
        except OSError:
            if proc.poll() is not None:
                pytest.fail(proc.stderr.read().decode()[-2000:])
            time.sleep(0.2)
    yield f"http://127.0.0.1:{port}{mcp_server.HTTP_PATH}"
    proc.terminate()
    proc.wait(timeout=10)


INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "test", "version": "0"}}}
ACCEPT = {"accept": "application/json, text/event-stream"}


@pytest.mark.parametrize("auth", [None, "Bearer wrong-key", KEY])   # the last: the key without "Bearer "
def test_http_refuses_requests_without_the_key(http_server, auth):
    headers = ACCEPT | ({"authorization": auth} if auth else {})
    assert httpx.post(http_server, json=INIT, headers=headers, timeout=10).status_code == 401


def test_http_refuses_a_foreign_host_header(http_server):
    r = httpx.post(http_server, json=INIT, timeout=10,
                   headers=ACCEPT | {"authorization": f"Bearer {KEY}", "host": "evil.example"})
    assert r.status_code == 421   # the SDK's DNS-rebinding protection on 127.0.0.1


def test_http_with_the_key(http_server):
    async def go():
        async with httpx2.AsyncClient(headers={"Authorization": f"Bearer {KEY}"}) as h:
            async with Client(streamable_http_client(http_server, http_client=h)) as c:
                names = [t.name for t in (await c.list_tools()).tools]
                return names, await c.call_tool("get_regional_demand", {"category": "beleza_saude"})
    names, result = _run(go())
    assert len(names) == 5 and not result.is_error and "region" in _text(result)
