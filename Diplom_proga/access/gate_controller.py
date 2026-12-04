"""
Контроллер виртуального шлагбаума / исполнительного устройства КПП.
Управляет состоянием проезда (ОТКРЫТ / ЗАКРЫТ) с автозакрытием и поддержкой
ручного вмешательства оператора.
"""

import threading
import time
from typing import Optional
import config


class GateController:
    """Потокобезопасный контроллер шлагбаума КПП."""

    CLOSED = "CLOSED"
    OPEN_AUTO = "OPEN_AUTO"
    OPEN_MANUAL = "OPEN_MANUAL"

    def __init__(self, auto_close_sec: Optional[float] = None) -> None:
        self.auto_close_sec: float = (
            auto_close_sec
            if auto_close_sec is not None
            else getattr(config, "GATE_AUTO_CLOSE_SEC", 5.0)
        )
        self._lock = threading.Lock()
        self._status: str = self.CLOSED
        self._plate: str = ""
        self._reason: str = "Шлагбаум закрыт"
        self._opened_at: float = 0.0
        self._opened_until: float = 0.0

    def trigger_auto_open(self, plate: str, reason: str = "") -> dict:
        """Автоматически открывает шлагбаум при подтверждении доступа (ALLOWED)."""
        with self._lock:
            now = time.time()
            self._status = self.OPEN_AUTO
            self._plate = plate
            self._reason = reason or f"Автоматический пропуск {plate}"
            self._opened_at = now
            self._opened_until = now + self.auto_close_sec
            return self._snapshot(now)

    def manual_open(self, plate: str = "РУЧНОЙ ПРОПУСК",
                    reason: str = "Открыт оператором вручную") -> dict:
        """Ручное открытие шлагбаума оператором."""
        with self._lock:
            now = time.time()
            self._status = self.OPEN_MANUAL
            self._plate = plate or "РУЧНОЙ ПРОПУСК"
            self._reason = reason
            self._opened_at = now
            self._opened_until = now + self.auto_close_sec
            return self._snapshot(now)

    def manual_close(self) -> dict:
        """Принудительное закрытие шлагбаума оператором."""
        with self._lock:
            now = time.time()
            self._status = self.CLOSED
            self._plate = ""
            self._reason = "Закрыт оператором"
            self._opened_until = 0.0
            return self._snapshot(now)

    def get_state(self) -> dict:
        """Возвращает актуальное состояние шлагбаума с учётом автозакрытия."""
        with self._lock:
            now = time.time()
            if self._status != self.CLOSED and now >= self._opened_until:
                self._status = self.CLOSED
                self._plate = ""
                self._reason = "Автоматически закрыт"
            return self._snapshot(now)

    def _snapshot(self, now: float) -> dict:
        is_open = self._status != self.CLOSED
        remaining = max(0.0, round(self._opened_until - now, 1)) if is_open else 0.0
        label = (
            "ОТКРЫТ (АВТО)" if self._status == self.OPEN_AUTO
            else "ОТКРЫТ (ВРУЧНУЮ)" if self._status == self.OPEN_MANUAL
            else "ЗАКРЫТ"
        )
        return {
            "status": self._status,
            "is_open": is_open,
            "label": label,
            "plate": self._plate,
            "reason": self._reason,
            "remaining_sec": remaining,
        }
