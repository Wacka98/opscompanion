"""MCP server for the five read-only data tools (opscompanion.tools.data).

MCP clients see the agent's own tools: the same names, descriptions and parameter
schemas the model is given, and each call runs the same code, so the result is the
one the agent would get. The memory tools are not served (they need an account).
The database is opened read-only (opscompanion.storage.db), and nothing here loads Qdrant
or the embedding model.

    python -m opscompanion.mcp_server                  # stdio: an MCP client starts it
    python -m opscompanion.mcp_server --http           # Streamable HTTP on 127.0.0.1:8765/mcp
    python -m opscompanion.mcp_server --db other.db    # another Olist database

Over HTTP every request needs `Authorization: Bearer <MCP_API_KEY>` (from .env, at
least 32 characters); the server refuses to start without one. It listens on
127.0.0.1 only, with the SDK's DNS-rebinding protection. MCP calls are not traced
in Phoenix and don't count against any account's usage limits.
"""
import argparse
import hmac
import json
import os
import sys
from pathlib import Path

import anyio
import mcp_types as types
from langchain_core.utils.function_calling import convert_to_openai_tool
from mcp.server import Server
from mcp.shared.exceptions import MCPError
from mcp_types.jsonrpc import INVALID_PARAMS

from opscompanion.storage import db
from opscompanion.tools.data import DATA_TOOLS

NAME = "opscompanion-data"
HTTP_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
HTTP_PATH = "/mcp"
MIN_KEY_CHARS = 32
_BY_NAME = {t.name: t for t in DATA_TOOLS}


def tool_definitions() -> list[types.Tool]:
    """The data tools as MCP tools, with the schema the agent's model receives."""
    out = []
    for tool in DATA_TOOLS:
        spec = convert_to_openai_tool(tool)["function"]
        out.append(types.Tool(
            name=spec["name"], description=spec["description"], input_schema=spec["parameters"],
            annotations=types.ToolAnnotations(read_only_hint=True, destructive_hint=False,
                                              idempotent_hint=True, open_world_hint=False)))
    return out


def build_server(engine=None) -> Server:
    """The MCP server. engine: the database to query (default: the one in effect now)."""
    engine = engine if engine is not None else db._engine()
    tools = tool_definitions()

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=tools)

    async def call_tool(ctx, params):
        tool = _BY_NAME.get(params.name)
        if tool is None:
            raise MCPError(INVALID_PARAMS, f"Unknown tool: {params.name}. "
                                           f"This server has: {', '.join(_BY_NAME)}")

        def run():
            db.use_engine(engine)            # this worker thread's own context
            return tool.invoke(params.arguments or {})

        try:
            text = await anyio.to_thread.run_sync(run)
        except Exception as e:               # bad arguments, a database error: the caller sees it
            return types.CallToolResult(is_error=True, content=[
                types.TextContent(type="text", text=json.dumps({"error": str(e)}))])
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)])

    return Server(NAME, on_list_tools=list_tools, on_call_tool=call_tool)


class BearerKey:
    """ASGI wrapper: every HTTP request must carry `Authorization: Bearer <key>`."""

    def __init__(self, app, key: str):
        self.app, self.key = app, key.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            header = dict(scope.get("headers") or []).get(b"authorization", b"")
            given = header[7:] if header[:7].lower() == b"bearer " else b""
            if not hmac.compare_digest(given, self.key):
                await send({"type": "http.response.start", "status": 401, "headers": [
                    (b"content-type", b"application/json"),
                    (b"www-authenticate", b'Bearer realm="opscompanion-mcp"')]})
                await send({"type": "http.response.body",
                            "body": b'{"error": "missing or wrong Bearer key (MCP_API_KEY)"}'})
                return
        await self.app(scope, receive, send)


def http_app(server: Server, key: str):
    """The Streamable HTTP app at /mcp, behind the Bearer key."""
    if len(key or "") < MIN_KEY_CHARS:
        raise ValueError(f"MCP_API_KEY must be at least {MIN_KEY_CHARS} characters")
    return BearerKey(server.streamable_http_app(streamable_http_path=HTTP_PATH, host=HTTP_HOST), key)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m opscompanion.mcp_server",
                                 description="MCP server for OpsCompanion's five read-only data tools.")
    ap.add_argument("--db", default=db.DEFAULT_DB_PATH, help="Olist SQLite database (default: data/olist.db)")
    ap.add_argument("--http", action="store_true", help=f"serve Streamable HTTP on {HTTP_HOST} instead of stdio")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"HTTP port (default {DEFAULT_PORT})")
    args = ap.parse_args(argv)

    if not Path(args.db).is_file():
        print(f"opscompanion-mcp: no database at {args.db} (build data/olist.db first, see docs/setup.md)",
              file=sys.stderr)
        return 2
    server = build_server(db.make_engine(args.db))

    if not args.http:                        # stdio: stdout carries the protocol, so log to stderr only
        from mcp.server.stdio import stdio_server

        async def serve():
            async with stdio_server() as (read, write):
                await server.run(read, write, server.create_initialization_options())
        anyio.run(serve)
        return 0

    from dotenv import load_dotenv
    import uvicorn
    load_dotenv(".env")                # from the directory it's started in (the project root)
    try:
        app = http_app(server, os.getenv("MCP_API_KEY", ""))
    except ValueError as e:
        print(f"opscompanion-mcp: {e}; set it in .env (docs/setup.md has a command that makes one)",
              file=sys.stderr)
        return 2
    print(f"opscompanion-mcp: http://{HTTP_HOST}:{args.port}{HTTP_PATH} (Bearer key required)", file=sys.stderr)
    uvicorn.run(app, host=HTTP_HOST, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
