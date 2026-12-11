import pytest
from opscompanion.tools.tools import _resolve_category

# Runs on the test database (always, so in CI) and on data/olist.db when it exists.
pytestmark = pytest.mark.usefixtures("olist_db")

@pytest.mark.parametrize("name", ["beleza_saude", "belezasaude", "Beleza Saude", "BELEZA_SAUDE"])
def test_variants_resolve(name):
    assert _resolve_category(name) == ("beleza_saude", None)

def test_partial_name_passes_through():
    assert _resolve_category("ferramentas") == ("ferramentas", None)

def test_unknown_is_rejected():
    name, problem = _resolve_category("nonexistent-cat-1")
    assert name is None and "No data found" in problem["result"]

def test_empty_means_all():
    assert _resolve_category("") == ("", None)
