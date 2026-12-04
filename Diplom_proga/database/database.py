"""
Модуль работы с SQLite базой данных.
Блоки 19, 23: таблицы vehicles и passages.
"""

import sqlite3
import time
from datetime import datetime
import config


class Database:
    """Локальная SQLite база данных."""

    def __init__(self, db_path: str = None) -> None:
        self.db_path: str = db_path or config.DATABASE_PATH
        self._persistent_conn = None  # Для in-memory БД
        self._init_tables()

    def _get_conn(self):
        if self.db_path == ":memory:" or self.db_path.startswith(":memory:"):
            if self._persistent_conn is None:
                self._persistent_conn = sqlite3.connect(":memory:")
                self._persistent_conn.row_factory = sqlite3.Row
            return self._persistent_conn
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_tables(self):
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS vehicles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate TEXT UNIQUE NOT NULL,
                description TEXT,
                access_allowed INTEGER DEFAULT 1,
                valid_from TEXT,
                valid_until TEXT,
                created_at TEXT DEFAULT (datetime('now', 'localtime')),
                updated_at TEXT DEFAULT (datetime('now', 'localtime'))
            );

            CREATE TABLE IF NOT EXISTS passages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate TEXT NOT NULL,
                timestamp REAL NOT NULL,
                access_status TEXT NOT NULL DEFAULT 'DENIED',
                access_reason TEXT,
                confidence REAL DEFAULT 0,
                score REAL DEFAULT 0,
                image_path TEXT,
                plate_image_path TEXT,
                direction TEXT DEFAULT 'IN',
                processing_time REAL DEFAULT 0,
                created_at TEXT DEFAULT (datetime('now', 'localtime'))
            );

            CREATE INDEX IF NOT EXISTS idx_passages_plate ON passages(plate);
            CREATE INDEX IF NOT EXISTS idx_passages_timestamp ON passages(timestamp);
            CREATE INDEX IF NOT EXISTS idx_passages_created ON passages(created_at);
            CREATE INDEX IF NOT EXISTS idx_vehicles_plate ON vehicles(plate);
        """)
        conn.commit()

    def _close_conn(self, conn):
        """Закрывает соединение только для файловых БД."""
        if self.db_path != ":memory:" and not self.db_path.startswith(":memory:"):
            conn.close()

    # === Транспортные средства ===

    def add_vehicle(self, plate: str, description: str = None,
                    access_allowed: int = 1, valid_from: str = None,
                    valid_until: str = None) -> bool:
        conn = self._get_conn()
        try:
            conn.execute(
                "INSERT INTO vehicles (plate, description, access_allowed, valid_from, valid_until) "
                "VALUES (?, ?, ?, ?, ?)",
                (plate.upper(), description, access_allowed, valid_from, valid_until)
            )
            conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False
        finally:
            self._close_conn(conn)

    def get_vehicle(self, plate: str):
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM vehicles WHERE plate = ?", (plate.upper(),)
            ).fetchone()
            return dict(row) if row else None
        finally:
            self._close_conn(conn)

    def get_all_vehicles(self) -> list[dict]:
        conn = self._get_conn()
        try:
            rows = conn.execute("SELECT * FROM vehicles ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]
        finally:
            self._close_conn(conn)

    def update_vehicle(self, plate: str, **kwargs) -> bool:
        conn = self._get_conn()
        try:
            allowed = {"new_plate", "description", "access_allowed", "valid_from", "valid_until"}
            fields = {}
            for k, v in kwargs.items():
                if k not in allowed:
                    continue
                if k == "new_plate":
                    if v:
                        fields["plate"] = str(v).upper()
                else:
                    fields[k] = v
            if not fields:
                return False
            fields["updated_at"] = datetime.now().isoformat()
            set_clause = ", ".join(f"{k} = ?" for k in fields)
            values = list(fields.values()) + [plate.upper()]
            cur = conn.execute(f"UPDATE vehicles SET {set_clause} WHERE plate = ?", values)
            conn.commit()
            return cur.rowcount > 0
        except sqlite3.IntegrityError:
            return False
        finally:
            self._close_conn(conn)

    def delete_vehicle(self, plate: str) -> bool:
        conn = self._get_conn()
        try:
            conn.execute("DELETE FROM vehicles WHERE plate = ?", (plate.upper(),))
            conn.commit()
            return True
        finally:
            self._close_conn(conn)

    def block_vehicle(self, plate: str) -> bool:
        return self.update_vehicle(plate, access_allowed=0)

    def unblock_vehicle(self, plate: str) -> bool:
        return self.update_vehicle(plate, access_allowed=1)

    # === Проезды ===

    def add_passage(self, plate: str, access_status: str, access_reason: str = "",
                    confidence: float = 0, score: float = 0, image_path: str = None,
                    plate_image_path: str = None, direction: str = "IN",
                    processing_time: float = 0, timestamp: float = None) -> bool:
        if timestamp is None:
            timestamp = time.time()
        conn = self._get_conn()
        try:
            conn.execute(
                "INSERT INTO passages (plate, timestamp, access_status, access_reason, "
                "confidence, score, image_path, plate_image_path, direction, processing_time) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (plate.upper(), timestamp, access_status, access_reason,
                 confidence, score, image_path, plate_image_path, direction, processing_time)
            )
            conn.commit()
            return True
        finally:
            self._close_conn(conn)

    @staticmethod
    def _build_passage_filters(plate: str = None, date_from: str = None,
                               date_to: str = None, access_status: str = None) -> tuple[str, list]:
        clause = " WHERE 1=1"
        params: list = []
        if plate:
            clause += " AND plate LIKE ?"
            params.append(f"%{plate.upper()}%")
        if date_from:
            clause += " AND created_at >= ?"
            params.append(date_from)
        if date_to:
            end_bound = f"{date_to} 23:59:59" if len(date_to) == 10 else date_to
            clause += " AND created_at <= ?"
            params.append(end_bound)
        if access_status:
            clause += " AND access_status = ?"
            params.append(access_status)
        return clause, params

    def get_passage_by_id(self, passage_id: int):
        conn = self._get_conn()
        try:
            row = conn.execute("SELECT * FROM passages WHERE id = ?", (passage_id,)).fetchone()
            return dict(row) if row else None
        finally:
            self._close_conn(conn)

    def get_passages(self, plate: str = None, date_from: str = None,
                     date_to: str = None, access_status: str = None,
                     limit: int = 100, offset: int = 0) -> list[dict]:
        conn = self._get_conn()
        try:
            clause, params = self._build_passage_filters(plate, date_from, date_to, access_status)
            query = f"SELECT * FROM passages{clause} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            self._close_conn(conn)

    def get_passage_count(self, plate: str = None, date_from: str = None,
                          date_to: str = None, access_status: str = None) -> int:
        conn = self._get_conn()
        try:
            clause, params = self._build_passage_filters(plate, date_from, date_to, access_status)
            return conn.execute(f"SELECT COUNT(*) FROM passages{clause}", params).fetchone()[0]
        finally:
            self._close_conn(conn)