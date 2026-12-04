"""
Контроллер доступа транспортных средств (Блоки 18, 21, 22, 38).
Проверка номера в базе, проверка срока действия, формирование причины решения.
Безопасное поведение при ошибках: SYSTEM_ERROR / ACCESS_UNKNOWN.
"""

import logging
from datetime import datetime
from database.database import Database
import config

logger = logging.getLogger(__name__)


class AccessDecision:
    """Решение о доступе с причиной."""

    # Допустимые статусы
    ALLOWED = "ALLOWED"
    DENIED = "DENIED"
    SYSTEM_ERROR = "SYSTEM_ERROR"
    ACCESS_UNKNOWN = "ACCESS_UNKNOWN"
    RECOGNITION_UNCERTAIN = "RECOGNITION_UNCERTAIN"

    def __init__(self, status, reason, vehicle=None):
        self.status = status
        self.reason = reason
        self.vehicle = vehicle

    @property
    def is_allowed(self):
        return self.status == self.ALLOWED

    @property
    def is_denied(self):
        return self.status == self.DENIED

    @property
    def is_safe(self):
        """Любой статус кроме ALLOWED считается безопасным."""
        return self.status != self.ALLOWED

    def __repr__(self):
        return f"AccessDecision({self.status}, {self.reason!r})"


class AccessController:
    """
    Алгоритм проверки доступа:
      1. Поиск автомобиля в базе
      2. Проверка access_allowed
      3. Проверка valid_from / valid_until
      4. Формирование ALLOWED/DENIED с причиной

    Безопасное поведение (Блок 38):
      При любой ошибке БД — SYSTEM_ERROR (доступ НЕ разрешён).
    """

    def __init__(self, db=None):
        self.db = db or Database()

    def check_access(self, plate):
        """
        Полная проверка доступа.
        При любой ошибке возвращает безопасное решение (не ALLOWED).
        """
        # Пустой номер
        if not plate:
            return AccessDecision(
                AccessDecision.DENIED, "Номер не распознан"
            )

        # Запрос к БД с обработкой ошибок
        try:
            vehicle = self.db.get_vehicle(plate)
        except Exception as e:
            logger.error(f"Ошибка БД при проверке {plate}: {e}")
            return AccessDecision(
                AccessDecision.SYSTEM_ERROR,
                f"Ошибка доступа к базе данных: {e}"
            )

        # Автомобиль не найден в базе
        if vehicle is None:
            return AccessDecision(
                AccessDecision.DENIED, "Автомобиль отсутствует в базе"
            )

        # Проверка блокировки (access_allowed)
        if not vehicle.get("access_allowed", 0):
            return AccessDecision(
                AccessDecision.DENIED,
                "Автомобиль заблокирован",
                vehicle
            )

        # Проверка сроков действия
        try:
            return self._check_dates(vehicle)
        except Exception as e:
            logger.error(f"Ошибка проверки дат для {plate}: {e}")
            return AccessDecision(
                AccessDecision.SYSTEM_ERROR,
                f"Ошибка проверки сроков действия: {e}",
                vehicle
            )

    def _check_dates(self, vehicle):
        """Проверка valid_from / valid_until."""
        now = datetime.now()
        valid_from = vehicle.get("valid_from")
        valid_until = vehicle.get("valid_until")

        dt_from = self._parse_date(valid_from)
        dt_until = self._parse_date(valid_until, end_of_day=True)

        # Даты не заданы
        if dt_from is None and dt_until is None:
            if config.PERPETUAL_ACCESS_IF_NO_DATES:
                return AccessDecision(
                    AccessDecision.ALLOWED,
                    "Автомобиль найден в списке разрешённых (бессрочно)",
                    vehicle
                )
            else:
                return AccessDecision(
                    AccessDecision.DENIED,
                    "Сроки действия разрешения не указаны",
                    vehicle
                )

        # Разрешение ещё не вступило в силу
        if dt_from and now < dt_from:
            return AccessDecision(
                AccessDecision.DENIED,
                f"Разрешение ещё не вступило в силу (с {valid_from})",
                vehicle
            )

        # Срок разрешения истёк
        if dt_until and now > dt_until:
            return AccessDecision(
                AccessDecision.DENIED,
                f"Срок разрешения истёк ({valid_until})",
                vehicle
            )

        return AccessDecision(
            AccessDecision.ALLOWED,
            "Автомобиль найден в списке разрешённых",
            vehicle
        )

    @staticmethod
    def _parse_date(date_str, end_of_day: bool = False):
        """Парсит строку даты в datetime. Для YYYY-MM-DD с end_of_day=True включает весь день."""
        if not date_str:
            return None
        if isinstance(date_str, datetime):
            return date_str
        try:
            dt = datetime.fromisoformat(str(date_str).strip())
            if end_of_day and len(str(date_str).strip()) == 10:
                dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
            return dt
        except (ValueError, TypeError):
            return None