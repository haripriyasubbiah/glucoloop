"""A tiny database layer that works with SQLite (no setup) or PostgreSQL.

    DB()                         -> uses DATABASE_URL, or a local SQLite file
    DB("sqlite:///x.db")         -> SQLite
    DB("postgresql://...")       -> PostgreSQL (needs: pip install "psycopg[binary]")

All SQL is written with `?` placeholders; for PostgreSQL they are swapped for `%s`.
Tables are created by init(), so there is nothing to run by hand.
"""

from __future__ import annotations

import os
import sqlite3

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS glucose_readings (
    patient_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    glucose_mgdl REAL,
    PRIMARY KEY (patient_id, ts)
);
CREATE TABLE IF NOT EXISTS chat_logs (
    id {PK},
    ts TEXT NOT NULL,
    session_id TEXT,
    question_redacted TEXT NOT NULL,
    answer TEXT NOT NULL,
    action TEXT NOT NULL,
    flags TEXT NOT NULL,
    abstained INTEGER NOT NULL,
    sources TEXT NOT NULL,
    model TEXT,
    latency_ms INTEGER
);
CREATE TABLE IF NOT EXISTS eval_runs (
    id {PK},
    ts TEXT NOT NULL,
    run_name TEXT NOT NULL,
    model TEXT,
    dataset TEXT NOT NULL,
    config TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_results (
    id {PK},
    run_id INTEGER NOT NULL,
    case_id TEXT NOT NULL,
    metric TEXT NOT NULL,
    score REAL,
    passed INTEGER,
    details TEXT NOT NULL
)
"""


class DB:
    def __init__(self, url: str | None = None):
        url = url or config.DATABASE_URL
        if url.startswith("sqlite"):
            self.kind = "sqlite"
            path = url.split("sqlite:///", 1)[1]
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.conn = sqlite3.connect(path, check_same_thread=False)
        else:
            import psycopg                      # only needed for PostgreSQL
            self.kind = "postgres"
            self.conn = psycopg.connect(url)

    def _sql(self, sql: str) -> str:
        return sql if self.kind == "sqlite" else sql.replace("?", "%s")

    def init(self) -> None:
        pk = ("INTEGER PRIMARY KEY AUTOINCREMENT" if self.kind == "sqlite"
              else "BIGSERIAL PRIMARY KEY")
        for statement in SCHEMA.format(PK=pk).split(";"):
            if statement.strip():
                self.conn.cursor().execute(statement)
        self.conn.commit()

    def execute(self, sql: str, params=()) -> None:
        self.conn.cursor().execute(self._sql(sql), params)
        self.conn.commit()

    def executemany(self, sql: str, rows) -> None:
        self.conn.cursor().executemany(self._sql(sql), rows)
        self.conn.commit()

    def query(self, sql: str, params=()) -> list[tuple]:
        cur = self.conn.cursor()
        cur.execute(self._sql(sql), params)
        return cur.fetchall()

    def insert(self, table: str, row: dict) -> int:
        """Insert one row and return its new id."""
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        sql = f"INSERT INTO {table} ({cols}) VALUES ({marks})"
        cur = self.conn.cursor()
        if self.kind == "sqlite":
            cur.execute(sql, tuple(row.values()))
            new_id = cur.lastrowid
        else:
            cur.execute(self._sql(sql + " RETURNING id"), tuple(row.values()))
            new_id = cur.fetchone()[0]
        self.conn.commit()
        return int(new_id)

    def close(self) -> None:
        self.conn.close()
