"""Shared test fixtures: the Olist test database (tests/olist_fixture.py), and
the real data/olist.db when it exists."""
from pathlib import Path

import pytest
from dotenv import load_dotenv

# .env first (it never overrides variables already set, so CI keeps its own): test
# modules read REDIS_URL, DATABASE_URL and QDRANT_API_KEY when they are imported.
load_dotenv()

from opscompanion.storage import db
from tests.olist_fixture import build

REAL_DB = Path(db.DEFAULT_DB_PATH)


@pytest.fixture(scope="session")
def fixture_db_path(tmp_path_factory):
    return build(tmp_path_factory.mktemp("olist") / "olist_fixture.db")


def _use(path: str):
    engine = db.make_engine(path)
    token = db.use_engine(engine)
    return engine, token


@pytest.fixture
def fixture_db(fixture_db_path):
    """Tools read the test database for the length of one test."""
    engine, token = _use(fixture_db_path)
    yield fixture_db_path
    db._current.reset(token)
    engine.dispose()


@pytest.fixture(params=["fixture", "real"])
def olist_db(request, fixture_db_path):
    """Runs a test on the test database, and again on data/olist.db when it exists."""
    if request.param == "real" and not REAL_DB.exists():
        pytest.skip("needs data/olist.db")
    engine, token = _use(fixture_db_path if request.param == "fixture" else str(REAL_DB))
    yield request.param
    db._current.reset(token)
    engine.dispose()


@pytest.fixture(autouse=True)
def _content_filter_off(monkeypatch):
    """CONTENT_FILTER is on by default and calls a safety model on every turn; tests fake
    their models, so it is off unless a test turns it on (tests/test_content_filter.py)."""
    monkeypatch.setenv("CONTENT_FILTER", "0")
