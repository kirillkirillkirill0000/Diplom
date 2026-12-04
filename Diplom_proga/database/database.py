"""
Модуль работы с SQLite базой данных.
Таблицы:
  - vehicles:   реестр разрешённых / заблокированных ТС
  - passages:   журнал событий проезда (с поддержкой ручной корректировки и типа ТС)
  - audit_logs: неизменяемый журнал аудита всех ручных правок и изменений
"""

import sqlite3
import time
from datetime import datetime
from typing import Optional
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
                self._persistent_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._persistent_conn.row_factory = sqlite3.Row
            return self._persistent_conn
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_tables(self):
        conn = self._get_conn()
        try:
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
                    plate_type TEXT DEFAULT '',
                    is_edited INTEGER DEFAULT 0,
                    original_plate TEXT,
                    created_at TEXT DEFAULT (datetime('now', 'localtime'))
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT,
                    action TEXT NOT NULL,
                    field_name TEXT,
                    old_value TEXT,
                    new_value TEXT,
                    comment TEXT NOT NULL,
                    created_at TEXT DEFAULT (datetime('now', 'localtime'))
                );

                CREATE TABLE IF NOT EXISTS parking_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate TEXT NOT NULL,
                    entry_time REAL NOT NULL,
                    exit_time REAL,
                    entry_passage_id INTEGER,
                    exit_passage_id INTEGER,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    duration_minutes REAL DEFAULT 0,
                    fee_amount REAL DEFAULT 0,
                    note TEXT DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_passages_plate ON passages(plate);
                CREATE INDEX IF NOT EXISTS idx_passages_timestamp ON passages(timestamp);
                CREATE INDEX IF NOT EXISTS idx_passages_created ON passages(created_at);
                CREATE INDEX IF NOT EXISTS idx_vehicles_plate ON vehicles(plate);
                CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_logs(entity_type, entity_id);
                CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at);
                CREATE INDEX IF NOT EXISTS idx_parking_status ON parking_sessions(status, plate);
            """)
            # Безопасная миграция для существующих БД без новых столбцов
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(passages)").fetchall()
            }
            migrations = [
                ("plate_type", "ALTER TABLE passages ADD COLUMN plate_type TEXT DEFAULT ''"),
                ("is_edited", "ALTER TABLE passages ADD COLUMN is_edited INTEGER DEFAULT 0"),
                ("original_plate", "ALTER TABLE passages ADD COLUMN original_plate TEXT"),
            ]
            for col_name, ddl in migrations:
                if col_name not in existing_cols:
                    conn.execute(ddl)
            conn.commit()
        finally:
            self._close_conn(conn)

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
            rows = conn.execute("SELECT * FROM vehicles ORDER BY created_at DESC, id DESC").fetchall()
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
            cur = conn.execute("DELETE FROM vehicles WHERE plate = ?", (plate.upper(),))
            conn.commit()
            return cur.rowcount > 0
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
                    processing_time: float = 0, timestamp: float = None,
                    plate_type: str = "") -> bool:
        return self.add_passage_with_id(
            plate=plate, access_status=access_status, access_reason=access_reason,
            confidence=confidence, score=score, image_path=image_path,
            plate_image_path=plate_image_path, direction=direction,
            processing_time=processing_time, timestamp=timestamp,
            plate_type=plate_type,
        ) > 0

    def add_passage_with_id(self, plate: str, access_status: str, access_reason: str = "",
                            confidence: float = 0, score: float = 0, image_path: str = None,
                            plate_image_path: str = None, direction: str = "IN",
                            processing_time: float = 0, timestamp: float = None,
                            plate_type: str = "") -> int:
        if timestamp is None:
            timestamp = time.time()
        conn = self._get_conn()
        try:
            cur = conn.execute(
                "INSERT INTO passages (plate, timestamp, access_status, access_reason, "
                "confidence, score, image_path, plate_image_path, direction, processing_time, plate_type) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (plate.upper(), timestamp, access_status, access_reason,
                 confidence, score, image_path, plate_image_path, direction, processing_time, plate_type or "")
            )
            conn.commit()
            return int(cur.lastrowid or 0)
        finally:
            self._close_conn(conn)

    @staticmethod
    def _build_passage_filters(plate: str = None, date_from: str = None,
                               date_to: str = None, access_status: str = None,
                               direction: str = None, only_edited: bool = False) -> tuple[str, list]:
        clause = " WHERE 1=1"
        params: list = []
        if plate:
            clause += " AND (plate LIKE ? OR COALESCE(original_plate, '') LIKE ?)"
            like = f"%{plate.upper()}%"
            params.extend([like, like])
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
        if direction:
            clause += " AND direction = ?"
            params.append(direction)
        if only_edited:
            clause += " AND is_edited = 1"
        return clause, params

    def get_passage_by_id(self, passage_id: int) -> Optional[dict]:
        conn = self._get_conn()
        try:
            row = conn.execute("SELECT * FROM passages WHERE id = ?", (passage_id,)).fetchone()
            return dict(row) if row else None
        finally:
            self._close_conn(conn)

    def get_passages(self, plate: str = None, date_from: str = None,
                     date_to: str = None, access_status: str = None,
                     direction: str = None, only_edited: bool = False,
                     limit: int = 100, offset: int = 0) -> list[dict]:
        conn = self._get_conn()
        try:
            clause, params = self._build_passage_filters(
                plate, date_from, date_to, access_status, direction, only_edited
            )
            query = f"SELECT * FROM passages{clause} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            self._close_conn(conn)

    def get_passage_count(self, plate: str = None, date_from: str = None,
                          date_to: str = None, access_status: str = None,
                          direction: str = None, only_edited: bool = False) -> int:
        conn = self._get_conn()
        try:
            clause, params = self._build_passage_filters(
                plate, date_from, date_to, access_status, direction, only_edited
            )
            return conn.execute(f"SELECT COUNT(*) FROM passages{clause}", params).fetchone()[0]
        finally:
            self._close_conn(conn)

    def get_today_stats(self) -> dict:
        """Возвращает статистику проездов за текущую дату."""
        today = datetime.now().strftime("%Y-%m-%d")
        return {
            "total": self.get_passage_count(date_from=today, date_to=today),
            "allowed": self.get_passage_count(date_from=today, date_to=today, access_status="ALLOWED"),
            "denied": self.get_passage_count(date_from=today, date_to=today, access_status="DENIED"),
            "uncertain": self.get_passage_count(date_from=today, date_to=today, access_status="RECOGNITION_UNCERTAIN"),
        }

    def update_passage_manual(self, passage_id: int, new_plate: str,
                              new_status: str, new_reason: str,
                              new_direction: str = None, new_plate_type: str = None,
                              comment: str = "") -> list[dict]:
        """
        Ручная корректировка записи журнала проезда с обязательным сохранением
        исходного номера и полной фиксацией изменений в таблице audit_logs.
        Возвращает список созданных записей аудита.
        """
        old_row = self.get_passage_by_id(passage_id)
        if not old_row:
            return []

        clean_plate = new_plate.upper()
        reason_clean = (new_reason or "").strip()
        comment_clean = (comment or "Ручная корректировка оператором").strip()
        direction_clean = new_direction or old_row.get("direction") or "UNKNOWN"
        plate_type_clean = new_plate_type if new_plate_type is not None else (old_row.get("plate_type") or "")

        orig_plate = old_row.get("original_plate") or old_row.get("plate")

        changes: list[tuple[str, str, str]] = []
        if clean_plate != (old_row.get("plate") or ""):
            changes.append(("plate", str(old_row.get("plate") or ""), clean_plate))
        if new_status != (old_row.get("access_status") or ""):
            changes.append(("access_status", str(old_row.get("access_status") or ""), new_status))
        if reason_clean != (old_row.get("access_reason") or ""):
            changes.append(("access_reason", str(old_row.get("access_reason") or ""), reason_clean))
        if direction_clean != (old_row.get("direction") or ""):
            changes.append(("direction", str(old_row.get("direction") or ""), direction_clean))

        if not changes:
            changes.append(("manual_review", "checked", f"{clean_plate} ({new_status})"))

        conn = self._get_conn()
        audit_entries: list[dict] = []
        try:
            conn.execute(
                "UPDATE passages SET plate = ?, access_status = ?, access_reason = ?, "
                "direction = ?, plate_type = ?, is_edited = 1, original_plate = ? WHERE id = ?",
                (clean_plate, new_status, reason_clean, direction_clean,
                 plate_type_clean, orig_plate, passage_id),
            )
            for field_name, old_val, new_val in changes:
                conn.execute(
                    "INSERT INTO audit_logs (entity_type, entity_id, action, field_name, "
                    "old_value, new_value, comment) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ("passage", str(passage_id), "MANUAL_EDIT", field_name,
                     old_val, new_val, comment_clean),
                )
                audit_entries.append({
                    "entity_type": "passage",
                    "entity_id": str(passage_id),
                    "action": "MANUAL_EDIT",
                    "field_name": field_name,
                    "old_value": old_val,
                    "new_value": new_val,
                    "comment": comment_clean,
                })
            conn.commit()
            return audit_entries
        finally:
            self._close_conn(conn)

    # === Аудит и логирование действий ===

    def add_audit_log(self, entity_type: str, entity_id: str, action: str,
                      field_name: str = "", old_value: str = "",
                      new_value: str = "", comment: str = "") -> bool:
        conn = self._get_conn()
        try:
            conn.execute(
                "INSERT INTO audit_logs (entity_type, entity_id, action, field_name, "
                "old_value, new_value, comment) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (entity_type, str(entity_id or ""), action, field_name or "",
                 str(old_value or ""), str(new_value or ""), comment or action)
            )
            conn.commit()
            return True
        finally:
            self._close_conn(conn)

    def get_audit_logs(self, entity_type: str = None, entity_id: str = None,
                       limit: int = 100, offset: int = 0) -> list[dict]:
        conn = self._get_conn()
        try:
            query = "SELECT * FROM audit_logs WHERE 1=1"
            params: list = []
            if entity_type:
                query += " AND entity_type = ?"
                params.append(entity_type)
            if entity_id:
                query += " AND entity_id = ?"
                params.append(str(entity_id))
            query += " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            self._close_conn(conn)

    # === Учёт времени пребывания (режим парковки / КПП) ===

    @staticmethod
    def _calculate_parking_fee(duration_min: float, free_minutes: int, hourly_rate: float) -> float:
        billable = max(0.0, duration_min - max(0, free_minutes))
        if billable <= 0:
            return 0.0
        return round((billable / 60.0) * max(0.0, hourly_rate), 2)

    def record_parking_movement(self, plate: str, direction: str = "UNKNOWN",
                                passage_id: int = None, timestamp: float = None,
                                free_minutes: int = None, hourly_rate: float = None) -> dict:
        """
        Фиксирует въезд/выезд ТС на территорию и рассчитывает время пребывания и тариф.
        """
        now = timestamp if timestamp is not None else time.time()
        free_min = config.PARKING_FREE_MINUTES if free_minutes is None else free_minutes
        rate = config.PARKING_HOURLY_RATE_BYN if hourly_rate is None else hourly_rate
        plate_u = plate.upper()

        conn = self._get_conn()
        try:
            active = conn.execute(
                "SELECT * FROM parking_sessions WHERE plate = ? AND status = 'ACTIVE' "
                "ORDER BY entry_time DESC LIMIT 1",
                (plate_u,)
            ).fetchone()

            if direction == "OUT" and active is not None:
                dur_min = max(0.0, round((now - active["entry_time"]) / 60.0, 1))
                fee = self._calculate_parking_fee(dur_min, free_min, rate)
                conn.execute(
                    "UPDATE parking_sessions SET exit_time = ?, exit_passage_id = ?, "
                    "status = 'CLOSED', duration_minutes = ?, fee_amount = ? WHERE id = ?",
                    (now, passage_id, dur_min, fee, active["id"])
                )
                conn.commit()
                return {"action": "EXIT", "duration_minutes": dur_min, "fee_amount": fee}

            if active is None and direction in ("IN", "UNKNOWN"):
                conn.execute(
                    "INSERT INTO parking_sessions (plate, entry_time, entry_passage_id, status) "
                    "VALUES (?, ?, ?, 'ACTIVE')",
                    (plate_u, now, passage_id)
                )
                conn.commit()
                return {"action": "ENTRY", "duration_minutes": 0.0, "fee_amount": 0.0}

            return {"action": "NONE", "duration_minutes": 0.0, "fee_amount": 0.0}
        finally:
            self._close_conn(conn)

    def close_parking_session_manual(self, session_id: int, free_minutes: int = None,
                                     hourly_rate: float = None) -> Optional[dict]:
        """Закрывает активную сессию парковки вручную (отметка выезда оператором)."""
        now = time.time()
        free_min = config.PARKING_FREE_MINUTES if free_minutes is None else free_minutes
        rate = config.PARKING_HOURLY_RATE_BYN if hourly_rate is None else hourly_rate
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM parking_sessions WHERE id = ? AND status = 'ACTIVE'",
                (session_id,)
            ).fetchone()
            if not row:
                return None
            dur_min = max(0.0, round((now - row["entry_time"]) / 60.0, 1))
            fee = self._calculate_parking_fee(dur_min, free_min, rate)
            conn.execute(
                "UPDATE parking_sessions SET exit_time = ?, status = 'CLOSED', "
                "duration_minutes = ?, fee_amount = ?, note = 'Закрыто оператором' WHERE id = ?",
                (now, dur_min, fee, session_id)
            )
            conn.commit()
            return {"id": session_id, "plate": row["plate"], "duration_minutes": dur_min, "fee_amount": fee}
        finally:
            self._close_conn(conn)

    def get_active_parking_sessions(self, limit: int = 50) -> list[dict]:
        conn = self._get_conn()
        try:
            now = time.time()
            rows = conn.execute(
                "SELECT * FROM parking_sessions WHERE status = 'ACTIVE' "
                "ORDER BY entry_time DESC LIMIT ?",
                (limit,)
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["elapsed_minutes"] = max(0, int((now - d["entry_time"]) // 60))
                d["entry_time_str"] = datetime.fromtimestamp(d["entry_time"]).strftime("%H:%M:%S")
                result.append(d)
            return result
        finally:
            self._close_conn(conn)

    def get_closed_parking_sessions(self, limit: int = 20) -> list[dict]:
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT * FROM parking_sessions WHERE status = 'CLOSED' "
                "ORDER BY exit_time DESC LIMIT ?",
                (limit,)
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["entry_time_str"] = datetime.fromtimestamp(d["entry_time"]).strftime("%H:%M:%S")
                d["exit_time_str"] = datetime.fromtimestamp(d["exit_time"]).strftime("%H:%M:%S") if d["exit_time"] else "—"
                result.append(d)
            return result
        finally:
            self._close_conn(conn)
