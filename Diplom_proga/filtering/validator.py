"""
Валидация белорусских номерных знаков (Блок 12).

Формат: 1234AB7
  Позиции 0-3 — цифры
  Позиции 4-5 — буквы из допустимого набора: А, В, Е, І, К, М, Н, О, Р, С, Т, Х
  Позиция 6   — цифра региона: 0-8
"""

from typing import Optional
import config


class ValidationResult:
    """Результат валидации номерного знака."""

    def __init__(self, plate_text: str) -> None:
        self.plate: str = plate_text
        self.errors: list[str] = []
        self.is_valid: bool = True

    def add_error(self, message: str) -> None:
        self.errors.append(message)
        self.is_valid = False

    def __bool__(self) -> bool:
        return self.is_valid

    def __repr__(self) -> str:
        if self.is_valid:
            return f"ValidationResult({self.plate!r}, valid)"
        return f"ValidationResult({self.plate!r}, errors={self.errors})"


class PlateValidator:
    """Проверка формата белорусского номерного знака."""

    def __init__(self) -> None:
        self.plate_length: int = config.PLATE_LENGTH
        self.allowed_letters: set[str] = config.PLATE_ALLOWED_LETTERS
        self.region_codes: set[int] = config.PLATE_REGION_CODES

    def validate(self, plate_text: str) -> ValidationResult:
        """Полная валидация номера."""
        result = ValidationResult(plate_text)

        if not plate_text:
            result.add_error("Пустой номер")
            return result

        if len(plate_text) != self.plate_length:
            result.add_error(
                f"Неверная длина: {len(plate_text)} (ожидается {self.plate_length})"
            )
            return result

        self._check_digits(result, plate_text)
        self._check_letters(result, plate_text)
        self._check_region(result, plate_text)
        return result

    def _check_digits(self, result: ValidationResult, plate: str) -> None:
        for pos in config.PLATE_DIGIT_POSITIONS[:4]:
            ch = plate[pos]
            if not ch.isdigit():
                result.add_error(
                    f"Позиция {pos + 1}: ожидалась цифра, получено '{ch}'"
                )

    def _check_letters(self, result: ValidationResult, plate: str) -> None:
        for pos in config.PLATE_LETTER_POSITIONS:
            ch = plate[pos]
            if ch not in self.allowed_letters:
                result.add_error(
                    f"Позиция {pos + 1}: недопустимая буква '{ch}' "
                    f"(допустимы: {''.join(sorted(self.allowed_letters))})"
                )

    def _check_region(self, result: ValidationResult, plate: str) -> None:
        ch = plate[6]
        if not ch.isdigit():
            result.add_error(
                f"Позиция 7: ожидалась цифра региона, получено '{ch}'"
            )
            return
        region = int(ch)
        if region not in self.region_codes:
            result.add_error(
                f"Позиция 7: недопустимый региональный код '{ch}' "
                f"(допустимы: {sorted(self.region_codes)})"
            )

    def is_valid_format(self, plate_text: str) -> bool:
        """Быстрая проверка — True/False."""
        return self.validate(plate_text).is_valid

    def get_region_name(self, plate_text: str) -> Optional[str]:
        """Возвращает название области по номеру."""
        if not plate_text or len(plate_text) < 7:
            return None
        try:
            region = int(plate_text[6])
            return config.PLATE_REGION_NAMES.get(region)
        except (ValueError, IndexError):
            return None