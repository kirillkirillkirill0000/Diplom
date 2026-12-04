"""
Нормализация белорусских номерных знаков (Блок 11).
Позиционно-зависимая коррекция символов OCR.

Формат белорусского номера: 1234AB7
  Позиции 0-3 — цифры
  Позиции 4-5 — буквы (А, В, Е, І, К, М, Н, О, Р, С, Т, Х)
  Позиция 6   — цифра региона (0-8)
"""

import re
import config


class PlateNormalizer:
    """Позиционно-зависимая нормализация белорусских номерных знаков."""

    def __init__(self) -> None:
        self.allowed_letters: set[str] = config.PLATE_ALLOWED_LETTERS
        self.latin_to_cyrillic: dict[str, str] = config.PLATE_LATIN_TO_CYRILLIC
        self.digit_to_letter: dict[str, str] = config.PLATE_DIGIT_TO_LETTER
        self.letter_to_digit: dict[str, str] = config.PLATE_LETTER_TO_DIGIT

    def normalize(self, text: str) -> str:
        """Базовая нормализация: удаление пробелов, дефисов, скобок/пунктуации, верхний регистр."""
        if not text:
            return ""
        text = text.strip().upper()
        return re.sub(r'[^0-9A-ZА-ЯЁІ]', '', text)

    def position_aware_fix(self, text: str) -> str:
        """
        Позиционно-зависимая коррекция символов.
        Для каждой позиции белорусского номера (1234AB7):
          0-3: ожидается цифра
          4-5: ожидается буква из допустимого набора
          6:   ожидается цифра региона (0-8)
        """
        if len(text) != config.PLATE_LENGTH:
            return text

        chars = list(text)
        for pos in range(config.PLATE_LENGTH):
            ch = chars[pos]
            if pos in config.PLATE_DIGIT_POSITIONS:
                chars[pos] = self._fix_to_digit(ch, pos)
            elif pos in config.PLATE_LETTER_POSITIONS:
                chars[pos] = self._fix_to_letter(ch, pos)

        return "".join(chars)

    def _fix_to_digit(self, ch: str, pos: int) -> str:
        """Исправляет символ в цифровой позиции."""
        if ch.isdigit():
            return ch
        if ch in self.latin_to_cyrillic:
            cyr = self.latin_to_cyrillic[ch]
            if cyr in self.letter_to_digit:
                return self.letter_to_digit[cyr]
        if ch in self.letter_to_digit:
            return self.letter_to_digit[ch]
        return ch

    def _fix_to_letter(self, ch: str, pos: int) -> str:
        """Исправляет символ в буквенной позиции."""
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

    def full_normalize(self, text: str) -> str:
        """Полная нормализация: очистка + удаление BY + позиционная коррекция."""
        text = self.normalize(text)
        if text.startswith("BY") and len(text) > config.PLATE_LENGTH:
            text = text[2:]
        if text.endswith("BY") and len(text) > config.PLATE_LENGTH:
            text = text[:-2]
        if len(text) == config.PLATE_LENGTH:
            text = self.position_aware_fix(text)
        return text

    @staticmethod
    def format_display(plate: str) -> str:
        """Форматирует внутренний номер '1234АВ7' в читаемый '1234 АВ-7'."""
        if not plate or len(plate) != 7:
            return plate or ""
        return f"{plate[:4]} {plate[4:6]}-{plate[6]}"
