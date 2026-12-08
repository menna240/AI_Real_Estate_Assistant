"""Stage 4: store the catalog in SQLite and read it back.

One table, shared columns as real columns, and the subtype-only fields as JSON
in `extra_json`. That is the usual "single table inheritance" shortcut: simple,
and adding a new property type needs no schema change.
"""
from __future__ import annotations

import json
import sqlite3

from models import PropertyCatalog, PropertyFactory

SCHEMA = """
CREATE TABLE IF NOT EXISTS properties (
    property_id   TEXT PRIMARY KEY,
    property_type TEXT NOT NULL,
    title         TEXT,
    city          TEXT,
    district      TEXT,
    price         REAL NOT NULL,
    area          REAL NOT NULL,
    bedrooms      INTEGER,
    bathrooms     INTEGER,
    finishing     TEXT,
    description   TEXT,
    compound      TEXT,
    extra_json    TEXT
);
CREATE INDEX IF NOT EXISTS idx_properties_city ON properties(city);
CREATE INDEX IF NOT EXISTS idx_properties_price ON properties(price);
"""

COLUMNS = ["property_id", "property_type", "title", "city", "district", "price",
           "area", "bedrooms", "bathrooms", "finishing", "description",
           "compound", "extra_json"]


class DatabaseManager:
    """Small wrapper around sqlite3. Use it as a context manager."""

    def __init__(self, db_path: str = "properties.db"):
        self._db_path = db_path
        self._connection = None

    # ---------- connection handling ----------
    @property
    def connection(self) -> sqlite3.Connection:
        if self._connection is None:
            self._connection = sqlite3.connect(self._db_path)
            self._connection.row_factory = sqlite3.Row
        return self._connection

    def connect(self) -> sqlite3.Connection:
        connection = self.connection
        connection.executescript(SCHEMA)
        return connection

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> "DatabaseManager":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.connection.commit()
        self.close()

    # ---------- writing ----------
    def save_catalog(self, catalog: PropertyCatalog) -> int:
        """Insert or update every property. Returns the number of rows written."""
        connection = self.connect()
        placeholders = ", ".join("?" for _ in COLUMNS)
        sql = f"INSERT OR REPLACE INTO properties ({', '.join(COLUMNS)}) VALUES ({placeholders})"
        rows = [tuple(prop.to_record()[c] for c in COLUMNS) for prop in catalog]
        connection.executemany(sql, rows)
        connection.commit()
        return len(rows)

    def clear(self) -> None:
        connection = self.connect()
        connection.execute("DELETE FROM properties")
        connection.commit()

    # ---------- reading ----------
    def count(self) -> int:
        row = self.connection.execute("SELECT COUNT(*) AS n FROM properties").fetchone()
        return int(row["n"])

    def fetch_records(self, filters: dict = None, limit: int = None) -> list:
        """Read rows with SQL filters (the database does the filtering, not Python)."""
        sql = "SELECT * FROM properties"
        where, params = self._build_where(filters or {})
        if where:
            sql += " WHERE " + where
        sql += " ORDER BY price ASC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [dict(row) for row in self.connection.execute(sql, params).fetchall()]

    @staticmethod
    def _build_where(filters: dict):
        clauses, params = [], []
        if filters.get("property_type"):
            clauses.append("property_type = ?")
            params.append(filters["property_type"])
        if filters.get("city"):
            clauses.append("city LIKE ?")
            params.append(f"%{filters['city']}%")
        if filters.get("district"):
            clauses.append("district LIKE ?")
            params.append(f"%{filters['district']}%")
        if filters.get("price_min") is not None:
            clauses.append("price >= ?")
            params.append(filters["price_min"])
        if filters.get("price_max") is not None:
            clauses.append("price <= ?")
            params.append(filters["price_max"])
        if filters.get("area_min") is not None:
            clauses.append("area >= ?")
            params.append(filters["area_min"])
        if filters.get("bedrooms_min") is not None:
            clauses.append("bedrooms >= ?")
            params.append(filters["bedrooms_min"])
        return " AND ".join(clauses), params

    def load_catalog(self) -> PropertyCatalog:
        """Rebuild real Property objects (correct subclass) from the database."""
        records = self.fetch_records()
        properties = []
        for record in records:
            payload = dict(record)
            payload["extra_json"] = payload.get("extra_json") or json.dumps({})
            properties.append(PropertyFactory.from_record(payload))
        return PropertyCatalog(properties)

    def run_query(self, sql: str, params: tuple = ()) -> list:
        """Escape hatch for a demo query (only used with our own SQL strings)."""
        return [dict(row) for row in self.connection.execute(sql, params).fetchall()]

    def statistics(self) -> dict:
        rows = self.run_query(
            "SELECT property_type, COUNT(*) AS total, "
            "ROUND(AVG(price)) AS average_price, ROUND(AVG(area)) AS average_area "
            "FROM properties GROUP BY property_type")
        return {row["property_type"]: row for row in rows}
