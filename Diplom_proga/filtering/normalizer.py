"""
Нормализация белорусских номерных знаков (Блок 11, СТБ 914-99).
Позиционно-зависимая коррекция символов OCR с учётом всех типов номеров:
  - PASSENGER: 1234АВ7 (легковые)
  - EV:        Е123АВ7 (электромобили)
  - TRUCK_BUS: АВ12347 (грузовые и автобусы)
  - TRAILER:   А1234В7 (прицепы и полуприцепы)
  - TAXI:      7ТАХ1234 (такси)
"""

import re
from typing import Optional
import config


class PlateNormalizer:
    """Позиционно-зависимая нормализация белорусских номерных знаков."""

    def __init__(self) -> None:
        self.allowed_letters: set[str] = config.PLATE_ALLOWED_LETTERS
        self.latin_to_cyrillic: dict[str, str] = config.PLATE_LATIN_TO_CYRILLIC
        self.digit_to_letter: dict[str, str] = config.PLATE_DIGIT_TO_LETTER
        self.letter_to_digit: dict[str, str] = config.PLATE_LETTER_TO_DIGIT
        self.templates: list[dict] = config.PLATE_TEMPLATES

    def normalize(self, text: str) -> str:
        """Базовая нормализация: удаление пробелов, дефисов, скобок/пунктуации, верхний регистр."""
        if not text:
            return ""
        text = text.strip().upper()
        return re.sub(r'[^0-9A-ZА-ЯЁІ]', '', text)

    def _fit_symbol(self, ch: str, expected: str) -> tuple[Optional[str], float]:
        """
        Подбирает символ под ожидаемый тип позиции и возвращает (символ, штраф).
        Если символ не может быть приведён к ожидаемому типу, возвращает (None, inf).
        """
        if expected == "D":
            d = self._fix_to_digit_strict(ch)
            if d is not None:
                return d, (0.0 if ch.isdigit() else 1.0)
            return None, float("inf")

        if expected == "R":
            d = self._fix_to_digit_strict(ch)
            if d is not None and int(d) in config.PLATE_REGION_CODES:
                return d, (0.0 if ch.isdigit() else 1.0)
            return None, float("inf")

        if expected == "R_TAXI":
            d = self._fix_to_digit_strict(ch)
            if d is not None and int(d) in config.PLATE_TAXI_REGION_CODES:
                return d, (0.0 if ch.isdigit() else 1.0)
            return None, float("inf")

        if expected == "L":
            if ch in self.allowed_letters:
                return ch, 0.0
            if ch in self.latin_to_cyrillic and self.latin_to_cyrillic[ch] in self.allowed_letters:
                return self.latin_to_cyrillic[ch], 0.1
            if ch in self.digit_to_letter and self.digit_to_letter[ch] in self.allowed_letters:
                return self.digit_to_letter[ch], 1.0
            return None, float("inf")

        if expected in ("E", "T", "A", "X"):
            target_cyr = self.latin_to_cyrillic.get(expected, expected)
            if ch == target_cyr:
                return target_cyr, 0.0
            if self.latin_to_cyrillic.get(ch) == target_cyr:
                return target_cyr, 0.1
            if expected == "A" and ch == "4":
                return "А", 1.2
            return None, float("inf")

        return None, float("inf")

    def _fix_to_digit_strict(self, ch: str) -> Optional[str]:
        if ch.isdigit():
            return ch
        if ch in self.latin_to_cyrillic:
            cyr = self.latin_to_cyrillic[ch]
            if cyr in self.letter_to_digit:
                return self.letter_to_digit[cyr]
        if ch in self.letter_to_digit:
            return self.letter_to_digit[ch]
        return None

    def _fix_to_digit(self, ch: str, pos: int) -> str:
        """Исправляет символ в цифровой позиции (для совместимости)."""
        fixed = self._fix_to_digit_strict(ch)
        return fixed if fixed is not None else ch

    def _fix_to_letter(self, ch: str, pos: int) -> str:
        """Исправляет символ в буквенной позиции (для совместимости)."""
        if ch in self.allowed_letters:
            return ch
        if ch in self.latin_to_cyrillic:
            mapped = self.latin_to_cyrillic[ch]
            if mapped in self.allowed_letters:
                return mapped
        if ch in self.digit_to_letter:
            candidate = self.digit_to_letter[ch]
            if candidate in self.allowed_letters:
                return candidate
        return ch

    def position_aware_fix(self, text: str) -> str:
        """
        Позиционно-зависимая коррекция символов с подбором наиболее вероятного
        шаблона белорусского номерного знака (легковой, электро, грузовой/автобус, прицеп, такси).
        """
        if not text:
            return text

        matching_templates = [t for t in self.templates if len(t["pattern"]) == len(text)]
        if not matching_templates:
            return text

        best_candidate: Optional[str] = None
        best_cost = float("inf")
        best_priority = 999

        for tmpl in matching_templates:
            chars: list[str] = []
            total_cost = 0.0
            possible = True
            for ch, expected in zip(text, tmpl["pattern"]):
                fixed_ch, cost = self._fit_symbol(ch, expected)
                if fixed_ch is None:
                    possible = False
                    break
                chars.append(fixed_ch)
                total_cost += cost
            if possible:
                if (total_cost < best_cost) or (
                    abs(total_cost - best_cost) < 1e-6 and tmpl["priority"] < best_priority
                ):
                    best_cost = total_cost
                    best_priority = tmpl["priority"]
                    best_candidate = "".join(chars)

        if best_candidate is not None:
            return best_candidate

        # Fallback: базовая позиционная коррекция для 7-символьного стандарта
        if len(text) == config.PLATE_LENGTH:
            chars = list(text)
            for pos in range(config.PLATE_LENGTH):
                if pos in config.PLATE_DIGIT_POSITIONS:
                    chars[pos] = self._fix_to_digit(chars[pos], pos)
                elif pos in config.PLATE_LETTER_POSITIONS:
                    chars[pos] = self._fix_to_letter(chars[pos], pos)
            return "".join(chars)
        return text

    def full_normalize(self, text: str) -> str:
        """Полная нормализация: очистка + удаление BY + позиционная коррекция по шаблонам."""
        text = self.normalize(text)
        if text.startswith("BY") and len(text) > config.PLATE_LENGTH:
            text = text[2:]
        if text.endswith("BY") and len(text) > config.PLATE_LENGTH:
            text = text[:-2]
        if len(text) in {len(t["pattern"]) for t in self.templates}:
            text = self.position_aware_fix(text)
        return text

    @staticmethod
    def format_display(plate: str, plate_type: str = None) -> str:
        """Форматирует внутренний номер в стандартный вид (например '1234 АВ-7', 'АВ 1234-7', 'Е123 АВ-7')."""
        if not plate:
            return ""
        if len(plate) == 8 and plate[1:4] == "ТАХ":
            return f"{plate[0]} {plate[1:4]} {plate[4:]}"
        if len(plate) != 7:
            return plate
        if plate[0] == "Е" and plate[1:4].isdigit():
            return f"{plate[0]}{plate[1:4]} {plate[4:6]}-{plate[6]}"
        if plate[:2].isalpha() and plate[2:6].isdigit():
            return f"{plate[:2]} {plate[2:6]}-{plate[6]}"
        if plate[0].isalpha() and plate[1:5].isdigit() and plate[5].isalpha():
            return f"{plate[0]} {plate[1:5]} {plate[5]}-{plate[6]}"
        return f"{plate[:4]} {plate[4:6]}-{plate[6]}"
