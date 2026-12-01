# db.py
import contextvars
import pandas as pd
from sqlalchemy import create_engine, text

DEFAULT_DB_PATH = "data/olist.db"


def make_engine(path: str):
    # mode=ro: the app can never write to the database, even by accident
    return create_engine(f"sqlite:///file:{path}?mode=ro&uri=true")


_default_engine = make_engine(DEFAULT_DB_PATH)
_current = contextvars.ContextVar("engine", default=_default_engine)


def use_engine(engine):
    """Point this session's queries at a different database."""
    return _current.set(engine)


def _engine():
    return _current.get()


def query(sql: str, params: dict = None) -> pd.DataFrame:
    """Run a SQL query and return a Pandas DataFrame."""
    with _engine().connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


def scalar(sql: str, params: dict = None):
    """Run a SQL query and return a single value."""
    with _engine().connect() as conn:
        return conn.execute(text(sql), params or {}).scalar()


def get_schema_summary() -> str:
    """Return a plain-text summary of all tables and their columns."""
    with _engine().connect() as conn:
        tables_res = conn.execute(
            text("SELECT name FROM sqlite_master WHERE type='table'")
        )
        tables = [r[0] for r in tables_res]
        lines = []
        for t in tables:
            cols_res = conn.execute(text(f"PRAGMA table_info({t})"))
            cols = [r[1] for r in cols_res]
            lines.append(f"{t}: {', '.join(cols)}")
    return "\n".join(lines)


# ---------- helpers for the Data tab ----------
def list_tables() -> list[str]:
    with _engine().connect() as conn:
        rows = conn.execute(text(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ))
        return [r[0] for r in rows]


def _checked(name: str) -> str:
    # Table names can't be bound as parameters, so validate against the real list
    if name not in list_tables():
        raise ValueError(f"Unknown table: {name}")
    return name


def table_columns(name: str) -> pd.DataFrame:
    name = _checked(name)
    df = query(f'PRAGMA table_info("{name}")')
    return df[["name", "type"]].rename(columns={"name": "column"})


def row_count(name: str) -> int:
    name = _checked(name)
    return scalar(f'SELECT COUNT(*) FROM "{name}"')


def load_table(name: str, limit: int = 500, offset: int = 0) -> pd.DataFrame:
    name = _checked(name)
    return query(f'SELECT * FROM "{name}" LIMIT :limit OFFSET :offset',
                 {"limit": limit, "offset": offset})


# Quick test: run `python db.py`
if __name__ == "__main__":
    print("📋 Schema:\n")
    print(get_schema_summary())

    print("\n🔍 Sample query, late orders:\n")
    df = query("""
        SELECT
            order_id,
            order_status,
            order_estimated_delivery_date,
            order_delivered_customer_date
        FROM orders
        WHERE order_status = 'delivered'
          AND order_delivered_customer_date > order_estimated_delivery_date
        LIMIT 5
    """)
    print(df.to_string(index=False))