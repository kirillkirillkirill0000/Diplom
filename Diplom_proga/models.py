"""
Модель события проезда (Блок 16).
PassageEvent — одно событие на один автомобиль.
"""

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PassageEvent:
    """
    Событие проезда транспортного средства.
    Один автомобиль = одно событие.
    """
    plate: str = ""
    timestamp: float = field(default_factory=time.time)
    confidence: float = 0.0
    score: float = 0.0
    image_path: Optional[str] = None
    plate_image_path: Optional[str] = None
    access_status: str = "DENIED"
    access_reason: str = ""
    direction: str = "UNKNOWN"
    processing_time: float = 0.0
    plate_type: str = ""
    operator_name: str = ""

    @property
    def is_allowed(self) -> bool:
        return self.access_status == "ALLOWED"

    @property
    def status_display(self) -> str:
        return {
            "ALLOWED": "ДОПУЩЕН",
            "DENIED": "ЗАПРЕЩЁН",
            "PENDING_OPERATOR": "ОЖИДАЕТ РЕШЕНИЯ",
            "SYSTEM_ERROR": "ОШИБКА",
            "RECOGNITION_UNCERTAIN": "НЕ РАСПОЗНАН",
        }.get(self.access_status, self.access_status)

    def to_dict(self) -> dict:
        return {
            "plate": self.plate,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "score": self.score,
            "image_path": self.image_path,
            "plate_image_path": self.plate_image_path,
            "access_status": self.access_status,
            "access_reason": self.access_reason,
            "direction": self.direction,
            "processing_time": self.processing_time,
            "plate_type": self.plate_type,
            "operator_name": self.operator_name,
        }