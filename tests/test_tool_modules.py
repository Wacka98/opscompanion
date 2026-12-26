"""The data tools live in one module, opscompanion.tools.data; the memory tools stay in
opscompanion.tools.tools next to _memory_store (the eval and red-team scripts swap it)."""
import subprocess
import sys

from opscompanion.tools import data
from opscompanion.tools import tools as T
from opscompanion.tools.tool_registry import DATA_TOOLS, REGISTRY


def test_the_data_tools_load_without_qdrant_or_the_embedding_model():
    """What an MCP server needs: the five data tools without the memory stack."""
    code = ("import sys; import opscompanion.tools.data as d; "
            "print(sorted(t.name for t in d.DATA_TOOLS)); "
            "print([m for m in ('opscompanion.memory.memory_store', 'qdrant_client', 'sentence_transformers') "
            "if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    names, loaded = out.stdout.strip().splitlines()[-2:]
    assert names == str(sorted(DATA_TOOLS))
    assert loaded == "[]"


def test_tools_re_exports_the_same_data_tool_objects():
    assert [t.name for t in data.DATA_TOOLS] == [e["name"] for e in REGISTRY if e["kind"] == "data"]
    for tool in data.DATA_TOOLS:
        assert getattr(T, tool.name) is tool
