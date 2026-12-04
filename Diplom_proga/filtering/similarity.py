"""
Группировка похожих результатов OCR (Блок 13).
Использует RapidFuzz (Levenshtein + ratio) для вычисления расстояния между строками.
"""

from typing import Union
from rapidfuzz import fuzz, distance
from ocr.tesseract_engine import OCRResult
import config

PlateEntry = Union[tuple[str, float, str], OCRResult]


class SimilarityGrouper:
    """Группировка похожих номеров для повышения точности."""

    def __init__(self, threshold: int = None) -> None:
        self.threshold: int = threshold or config.SIMILARITY_THRESHOLD

    def are_similar(self, plate1: str, plate2: str) -> bool:
        """Проверяет два номера на схожесть по нескольким метрикам."""
        if not plate1 or not plate2:
            return False
        ratio = fuzz.ratio(plate1, plate2)
        if ratio >= self.threshold:
            return True
        lev_dist = distance.Levenshtein.distance(plate1, plate2)
        if lev_dist <= 2:
            return True
        return False

    def get_similarity(self, plate1: str, plate2: str) -> float:
        """Возвращает процент схожести двух номеров."""
        if not plate1 or not plate2:
            return 0
        return fuzz.ratio(plate1, plate2)

    def get_levenshtein_distance(self, plate1: str, plate2: str) -> int:
        """Возвращает расстояние Левенштейна."""
        if not plate1 or not plate2:
            return max(len(plate1), len(plate2))
        return distance.Levenshtein.distance(plate1, plate2)

    def group_plates(self, plate_list: list[PlateEntry]) -> list[list[PlateEntry]]:
        """
        Группирует список похожих номеров.
        Возвращает список групп.
        """
        if not plate_list:
            return []

        groups: list[list[PlateEntry]] = []
        used: set[int] = set()

        for i, entry_i in enumerate(plate_list):
            if i in used:
                continue
            plate_i = entry_i[0] if isinstance(entry_i, tuple) else entry_i.text
            group: list[PlateEntry] = [entry_i]
            used.add(i)
            for j, entry_j in enumerate(plate_list):
                if j in used or j <= i:
                    continue
                plate_j = entry_j[0] if isinstance(entry_j, tuple) else entry_j.text
                if self.are_similar(plate_i, plate_j):
                    group.append(entry_j)
                    used.add(j)
            groups.append(group)

        return groups