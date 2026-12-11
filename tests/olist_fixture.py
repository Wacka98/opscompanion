"""A small Olist-shaped SQLite database for tests, with the awkward rows real data has.

Only the tables and columns the tools read. Every case below is deliberate:

  seller            state  product (category)              orders                         reviews
  S_SP1_LATE        SP     P_BEL_1 (beleza_saude)          14 delivered, 9 late           score 2 -> TIER_3
                                                           + 1 shipped (never counted)
  S_SP1_LATE        SP     P_BEL_3 (beleza_saude)          1 delivered, no delivery date  score 4
  S_SP2_GOOD        SP     P_BEL_2 (beleza_saude)          55 delivered, all early        score 5 -> TIER_1, HIGH risk
  S_SP3_MID         SP     P_FER_1 (ferramentas_jardim)    25 delivered, 2 late           score 3, one order with
                                                                                          two reviews -> TIER_2
  S_RJ_NOREV        RJ     P_MOV_1 (moveis_decoracao)      10 delivered, 5 late           none -> UNRATED
  S_MG_NOCAT        MG     P_NOCAT (no category name)      12 delivered, on time          score 4

  P_ART_1 (artes) has no sales at all: a category that exists but returns no rows.
  Customers of the no-delivery-date order are the only ones in AC, so AC's
  average delivery time is null.
"""
import sqlite3
from datetime import datetime, timedelta

MAX_PURCHASE = datetime(2018, 8, 29, 10, 0, 0)

SCHEMA = """
CREATE TABLE sellers (seller_id TEXT PRIMARY KEY, seller_zip_code_prefix TEXT,
                      seller_city TEXT, seller_state TEXT);
CREATE TABLE customers (customer_id TEXT PRIMARY KEY, customer_unique_id TEXT,
                        customer_city TEXT, customer_state TEXT);
CREATE TABLE products (product_id TEXT PRIMARY KEY, product_category_name TEXT);
CREATE TABLE orders (order_id TEXT PRIMARY KEY, customer_id TEXT, order_status TEXT,
                     order_purchase_timestamp TEXT, order_delivered_customer_date TEXT,
                     order_estimated_delivery_date TEXT);
CREATE TABLE order_items (order_id TEXT, order_item_id INTEGER, product_id TEXT,
                          seller_id TEXT, price REAL, freight_value REAL);
CREATE TABLE order_reviews (review_id TEXT, order_id TEXT, review_score INTEGER);
"""

SELLERS = [("S_SP1_LATE", "SP"), ("S_SP2_GOOD", "SP"), ("S_SP3_MID", "SP"),
           ("S_RJ_NOREV", "RJ"), ("S_MG_NOCAT", "MG")]
PRODUCTS = [("P_BEL_1", "beleza_saude"), ("P_BEL_2", "beleza_saude"), ("P_BEL_3", "beleza_saude"),
            ("P_FER_1", "ferramentas_jardim"), ("P_MOV_1", "moveis_decoracao"),
            ("P_NOCAT", None), ("P_ART_1", "artes")]
CITIES = {"SP": "sao paulo", "RJ": "rio de janeiro", "MG": "belo horizonte", "AC": "rio branco"}

# (seller, product, delivered orders, late orders, review score or None, customer state, price)
GROUPS = [
    ("S_SP1_LATE", "P_BEL_1", 14, 9, 2, "RJ", 50.0),
    ("S_SP2_GOOD", "P_BEL_2", 55, 0, 5, "SP", 30.0),
    ("S_SP3_MID", "P_FER_1", 25, 2, 3, "MG", 80.0),
    ("S_RJ_NOREV", "P_MOV_1", 10, 5, None, "SP", 120.0),
    ("S_MG_NOCAT", "P_NOCAT", 12, 0, 4, "RJ", 15.0),
]


def _ts(d: datetime) -> str:
    return d.strftime("%Y-%m-%d %H:%M:%S")


def build(path) -> str:
    """Create the database at path (a new file) and return the path as text."""
    con = sqlite3.connect(str(path))
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO sellers VALUES (?, '01000', 'cidade', ?)", SELLERS)
    con.executemany("INSERT INTO products VALUES (?, ?)", PRODUCTS)
    n = 0

    def order(seller, product, state, price, status="delivered", late=False,
              delivered=True, scores=()):
        nonlocal n
        n += 1
        oid, cid = f"O{n:04d}", f"C{n:04d}"
        bought = MAX_PURCHASE - timedelta(days=n)
        estimated = bought + timedelta(days=10)
        arrived = estimated + timedelta(days=3 if late else -2)
        con.execute("INSERT INTO customers VALUES (?, ?, ?, ?)", (cid, cid, CITIES[state], state))
        con.execute("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)",
                    (oid, cid, status, _ts(bought),
                     _ts(arrived) if delivered and status == "delivered" else None, _ts(estimated)))
        con.execute("INSERT INTO order_items VALUES (?, 1, ?, ?, ?, 5.0)", (oid, product, seller, price))
        for k, s in enumerate(scores):
            con.execute("INSERT INTO order_reviews VALUES (?, ?, ?)", (f"R{n:04d}_{k}", oid, s))

    for seller, product, count, late, score, state, price in GROUPS:
        for i in range(count):
            scores = () if score is None else (score,)
            if seller == "S_SP3_MID" and i == 0:
                scores = (score, score)          # one order reviewed twice
            order(seller, product, state, price, late=i < late, scores=scores)
    order("S_SP1_LATE", "P_BEL_1", "RJ", 50.0, status="shipped", scores=(1,))     # never delivered
    order("S_SP1_LATE", "P_BEL_3", "AC", 40.0, delivered=False, scores=(4,))      # delivered, no date
    con.commit()
    con.close()
    return str(path)
