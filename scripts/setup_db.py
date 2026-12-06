from pathlib import Path
import os
import pandas as pd
from sqlalchemy import create_engine, text

ROOT     = Path(__file__).resolve().parent.parent
RAW_DIR  = str(ROOT / "data" / "raw")
DB_PATH  = str(ROOT / "data" / "olist.db")
ENGINE   = create_engine(f"sqlite:///{DB_PATH}")

# Map CSV filename → table name
CSV_MAP = {
    "olist_orders_dataset.csv":                "orders",
    "olist_order_items_dataset.csv":           "order_items",
    "olist_order_payments_dataset.csv":        "order_payments",
    "olist_order_reviews_dataset.csv":         "order_reviews",
    "olist_products_dataset.csv":              "products",
    "olist_customers_dataset.csv":             "customers",
    "olist_sellers_dataset.csv":               "sellers",
    "olist_geolocation_dataset.csv":           "geolocation",
}

def load_all():
    os.makedirs(RAW_DIR, exist_ok=True)
    for fname, tname in CSV_MAP.items():
        fpath = os.path.join(RAW_DIR, fname)
        if not os.path.exists(fpath):
            print(f"⚠️  Missing: {fpath} — skipping")
            continue
        df = pd.read_csv(fpath, low_memory=False)
        df.to_sql(tname, ENGINE, if_exists="replace", index=False)
        print(f"✅  Loaded {len(df):,} rows → table '{tname}'")

def verify():
    with ENGINE.connect() as conn:
        for tname in CSV_MAP.values():
            try:
                res = conn.execute(text(f"SELECT COUNT(*) FROM {tname}"))
                count = res.scalar()
                print(f"   {tname}: {count:,} rows")
            except Exception:
                print(f"   {tname}: ❌ not found")

if __name__ == "__main__":
    print("\n🔧 Loading Olist CSVs into SQLite...\n")
    load_all()
    print("\n📊 Verification:\n")
    verify()
    print("\n✅  Database ready at:", DB_PATH)

