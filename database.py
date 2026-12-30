"""Sample commerce database and fixed, parameterized query operations."""
from pathlib import Path
import sqlite3

DEFAULT_DB = Path(__file__).parent / "data" / "commerce.sqlite3"


def initialize_database(path: Path = DEFAULT_DB) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.executescript("""
        CREATE TABLE IF NOT EXISTS customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS products (
          id INTEGER PRIMARY KEY, name TEXT NOT NULL, price_cents INTEGER NOT NULL,
          stock INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS orders (
          id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id),
          product_id INTEGER NOT NULL REFERENCES products(id), quantity INTEGER NOT NULL,
          total_cents INTEGER NOT NULL, status TEXT NOT NULL, order_date TEXT NOT NULL);
        """)
        connection.executemany("INSERT OR IGNORE INTO customers VALUES (?, ?)", [
            (1, "Ava Patel"), (2, "Noah Kim"), (3, "Mia Chen")])
        connection.executemany("INSERT OR IGNORE INTO products VALUES (?, ?, ?, ?)", [
            (1, "Wireless Mouse", 2500, 42), (2, "USB-C Hub", 4900, 18),
            (3, "Desk Lamp", 3500, 7)])
        connection.executemany("INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", [
            (1001, 1, 1, 2, 5000, "delivered", "2026-01-04"),
            (1002, 2, 2, 1, 4900, "shipped", "2026-01-06"),
            (1003, 3, 3, 3, 10500, "delivered", "2026-01-09"),
            (1004, 1, 2, 2, 9800, "pending", "2026-01-12"),
            (1005, 2, 1, 1, 2500, "cancelled", "2026-01-15"),
            (1006, 3, 1, 4, 10000, "shipped", "2026-01-18")])


def query_commerce(operation: str, *, customer: str = "", product: str = "",
                   status: str = "", order_id: int | None = None,
                   limit: int = 20, path: Path = DEFAULT_DB) -> dict:
    """Run a named operation. Values are bound as parameters."""
    limit = max(1, min(int(limit), 100))
    filters, values = [], []
    for value, clause in [(customer, "c.name LIKE ?"), (product, "p.name LIKE ?"),
                          (status, "LOWER(o.status) = ?")]:
        if value:
            filters.append(clause)
            values.append(value.lower() if clause.startswith("LOWER") else f"%{value}%")
    if order_id is not None:
        filters.append("o.id = ?")
        values.append(order_id)
    where = " WHERE " + " AND ".join(filters) if filters else ""
    joins = " FROM orders o JOIN customers c ON c.id=o.customer_id JOIN products p ON p.id=o.product_id"
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        if operation == "orders":
            sql = ("SELECT o.id, c.name AS customer, p.name AS product, o.quantity, "
                   "o.total_cents / 100.0 AS total_usd, o.status, o.order_date" + joins + where +
                   " ORDER BY o.id DESC LIMIT ?")
            rows = connection.execute(sql, [*values, limit]).fetchall()
        elif operation == "sales_summary":
            sql = ("SELECT COUNT(*) AS order_count, COALESCE(SUM(o.total_cents),0) / 100.0 "
                   "AS total_usd" + joins + where + (" AND " if where else " WHERE ") +
                   "o.status != 'cancelled'")
            rows = connection.execute(sql, values).fetchall()
        elif operation == "top_customers":
            sql = ("SELECT c.name AS customer, SUM(o.total_cents) / 100.0 AS total_usd" + joins +
                   where + (" AND " if where else " WHERE ") + "o.status != 'cancelled' "
                   "GROUP BY c.id, c.name ORDER BY total_usd DESC LIMIT ?")
            rows = connection.execute(sql, [*values, limit]).fetchall()
        elif operation == "inventory":
            sql = ("SELECT name AS product, price_cents / 100.0 AS price_usd, stock "
                   "FROM products WHERE name LIKE ? ORDER BY name LIMIT ?")
            rows = connection.execute(sql, [f"%{product}%", limit]).fetchall()
        else:
            raise ValueError("Unknown database operation")
    return {"operation": operation, "rows": [dict(row) for row in rows]}
