"""SQLite database connection manager."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from config.settings import get_settings


class DatabaseManager:
    """Thread-safe SQLite connection factory with foreign keys and WAL enabled."""

    def __init__(self, db_path: Path | str | None = None):
        resolved = Path(db_path) if db_path is not None else get_settings().database_path
        self.db_path = resolved
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


_DEFAULT_DB: DatabaseManager | None = None


def get_db_manager(db_path: Path | str | None = None) -> DatabaseManager:
    global _DEFAULT_DB
    if db_path is not None:
        return DatabaseManager(db_path)
    if _DEFAULT_DB is None:
        _DEFAULT_DB = DatabaseManager()
    return _DEFAULT_DB
