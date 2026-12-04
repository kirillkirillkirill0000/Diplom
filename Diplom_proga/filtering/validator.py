"""
Валидация белорусских номерных знаков (Блок 12, СТБ 914-99).
Поддерживает все основные типы регистрационных знаков РБ:
  - PASSENGER: 1234АВ7  (легковые / стандартные)
  - EV:        Е123АВ7  (электромобили)
  - TRUCK_BUS: АВ12347  (грузовые автомобили и автобусы)
  - TRAILER:   А1234В7  (прицепы и полуприцепы)
  - TAXI:      7ТАХ1234 (автомобили-такси)
"""

from typing import Optional
import config


class ValidationResult:
    """Результат валидации номерного знака."""

    def __init__(self, plate_text: str) -> None:
        self.plate: str = plate_text
        self.errors: list[str] = []
        self.is_valid: bool = True
        self.plate_type: Optional[str] = None
        self.plate_type_label: Optional[str] = None

    def add_error(self, message: str) -> None:
        self.errors.append(message)
        self.is_valid = False

    def __bool__(self) -> bool:
        return self.is_valid

    def __repr__(self) -> str:
        if self.is_valid:
            return f"ValidationResult({self.plate!r}, valid, type={self.plate_type})"
        return f"ValidationResult({self.plate!r}, errors={self.errors})"


class PlateValidator:
    """Проверка формата белорусского номерного знака всех категорий ТС."""

    def __init__(self) -> None:
        self.plate_length: int = config.PLATE_LENGTH
        self.allowed_letters: set[str] = config.PLATE_ALLOWED_LETTERS
        self.region_codes: set[int] = config.PLATE_REGION_CODES
        self.taxi_region_codes: set[int] = config.PLATE_TAXI_REGION_CODES
        self.templates: list[dict] = config.PLATE_TEMPLATES

    def _matches_template(self, plate: str, pattern: tuple[str, ...]) -> list[str]:
        """Возвращает список ошибок соответствия заданному шаблону (пустой = подходит)."""
        errors: list[str] = []
        if len(plate) != len(pattern):
            errors.append(f"Неверная длина: {len(plate)} (ожидается {len(pattern)})")
            return errors

        for pos, (ch, expected) in enumerate(zip(plate, pattern)):
            if expected == "D":
                if not ch.isdigit():
                    errors.append(f"Позиция {pos + 1}: ожидалась цифра, получено '{ch}'")
            elif expected == "R":
                if not ch.isdigit() or int(ch) not in self.region_codes:
                    errors.append(f"Позиция {pos + 1}: недопустимый код региона '{ch}'")
            elif expected == "R_TAXI":
                if not ch.isdigit() or int(ch) not in self.taxi_region_codes:
                    errors.append(f"Позиция {pos + 1}: недопустимый код региона такси '{ch}'")
            elif expected == "L":
                if ch not in self.allowed_letters:
                    errors.append(
                        f"Позиция {pos + 1}: недопустимая буква '{ch}' "
                        f"(допустимы: {''.join(sorted(self.allowed_letters))})"
                    )
            elif expected in ("E", "T", "A", "X"):
                target = config.PLATE_LATIN_TO_CYRILLIC.get(expected, expected)
                if ch != target:
                    errors.append(f"Позиция {pos + 1}: ожидалась буква '{target}', получено '{ch}'")
        return errors

    def validate(self, plate_text: str) -> ValidationResult:
        """Полная валидация номера с определением категории ТС."""
        result = ValidationResult(plate_text)

        if not plate_text:
            result.add_error("Пустой номер")
            return result

        valid_lengths = {len(t["pattern"]) for t in self.templates}
        if len(plate_text) not in valid_lengths:
            result.add_error(
                f"Неверная длина: {len(plate_text)} (ожидается {sorted(valid_lengths)})"
            )
            return result

        best_errors: Optional[list[str]] = None
        for tmpl in self.templates:
            if len(tmpl["pattern"]) != len(plate_text):
                continue
            errs = self._matches_template(plate_text, tmpl["pattern"])
            if not errs:
                result.is_valid = True
                result.plate_type = tmpl["type"]
                result.plate_type_label = config.PLATE_TYPE_LABELS.get(tmpl["type"], tmpl["type"])
                return result
            if best_errors is None or len(errs) < len(best_errors):
                best_errors = errs

        for err in (best_errors or ["Формат номера не соответствует СТБ 914-99"]):
            result.add_error(err)
        return result

    def is_valid_format(self, plate_text: str) -> bool:
        """Быстрая проверка — True/False."""
        return self.validate(plate_text).is_valid

    def get_plate_type(self, plate_text: str) -> Optional[str]:
        """Возвращает код типа номера ('PASSENGER', 'EV', 'TRUCK_BUS', 'TRAILER', 'TAXI')."""
        res = self.validate(plate_text)
        return res.plate_type if res.is_valid else None

    def get_plate_type_label(self, plate_text: str) -> Optional[str]:
        """Возвращает человекочитаемое название типа ТС по номеру."""
        res = self.validate(plate_text)
        return res.plate_type_label if res.is_valid else None

    def get_region_name(self, plate_text: str) -> Optional[str]:
        """Возвращает название области по номеру (учитывая разные типы номеров)."""
        res = self.validate(plate_text)
        if not res.is_valid:
            return None
        try:
            region_pos = 0 if res.plate_type == "TAXI" else 6
            region = int(plate_text[region_pos])
            return config.PLATE_REGION_NAMES.get(region)
        except (ValueError, IndexError):
            return None
