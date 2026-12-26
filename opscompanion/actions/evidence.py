"""Figures code adds to a request, from the read-only sales database, never from the model.

unit_price  the seller's average price for the product over the same window as the
            cited suggest_reorder result (delivered orders only), kept as an exact
            Decimal with two places. suggest_reorder doesn't return a price, and the
            model is never asked for one, so its input stays the same.
data_version  the database file's size and modification time, so a later check can tell
            whether the data changed since the request was made. "other database" when
            the session uses a database other than the default.
"""
import math
import os
from decimal import Decimal

from opscompanion.storage import db

CENT = Decimal("0.01")


def unit_price(product_id: str, seller_id: str, days_lookback: int) -> Decimal | None:
    df = db.query("""
        SELECT ROUND(AVG(oi.price), 2) AS price
        FROM   order_items oi
        JOIN   orders      o ON oi.order_id = o.order_id
        WHERE  oi.product_id = :product AND oi.seller_id = :seller
          AND  o.order_status = 'delivered'
          AND  o.order_purchase_timestamp >= DATE((SELECT MAX(order_purchase_timestamp) FROM orders), :days)
    """, {"product": product_id, "seller": seller_id, "days": f"-{int(days_lookback)} days"})
    if df.empty:
        return None
    value = df["price"].iloc[0]
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return Decimal(str(value)).quantize(CENT)


def data_version() -> str:
    if db._engine() is not db._default_engine:
        return "other database"
    try:
        st = os.stat(db.DEFAULT_DB_PATH)
    except OSError:
        return "unknown"
    return f"{st.st_size}:{st.st_mtime_ns}"
