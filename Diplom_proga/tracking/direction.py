"""
Определение направления движения (Блок 29).
Виртуальная линия для определения ВЪЕЗД/ВЫЕЗД.
"""

from typing import TYPE_CHECKING
import config

if TYPE_CHECKING:
    from tracking.vehicle_tracker import TrackedVehicle


class DirectionDetector:
    """
    Определяет направление пересечения виртуальной линии.
    Линия горизонтальная на заданной Y-координате.
    """

    def __init__(self, line_y: int = None, frame_height: int = None) -> None:
        if line_y is not None:
            self.line_y: int = line_y
        elif frame_height is not None:
            self.line_y = frame_height // 2
        else:
            self.line_y = 360

    def detect_direction(self, vehicle: "TrackedVehicle") -> str:
        """
        Определяет направление по истории центров трека.
        Возвращает "IN", "OUT" или "UNKNOWN".
        """
        history = vehicle.center_history
        if len(history) < 2:
            return "UNKNOWN"

        _, first_y, _ = history[0]
        _, last_y, _ = history[-1]

        crossed_from_above = first_y < self.line_y and last_y >= self.line_y
        crossed_from_below = first_y > self.line_y and last_y <= self.line_y

        if crossed_from_above:
            return "IN"
        elif crossed_from_below:
            return "OUT"

        return "UNKNOWN"

    def set_line_y(self, y: int) -> None:
        self.line_y = y

    def set_line_from_frame(self, frame_height: int, ratio: float = 0.5) -> None:
        """Устанавливает линию как долю высоты кадра."""
        self.line_y = int(frame_height * ratio)