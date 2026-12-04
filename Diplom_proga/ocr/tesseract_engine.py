"""
Движок OCR на базе Tesseract.
Выполняет множественные попытки распознавания с разной предобработкой.
"""

import time
import logging
from dataclasses import dataclass, field
from typing import Optional
import pytesseract
import cv2
import config
from preprocessing.image_processor import ImageProcessor

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    """Результат одного распознавания."""
    text: str = ""
    confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)
    frame_id: int = 0
    bbox: Optional[tuple] = None
    image_quality: float = 0.0
    processing_time: float = 0.0
    strategy: str = ""

    @property
    def is_valid(self) -> bool:
        return bool(self.text) and self.confidence >= config.OCR_CONFIDENCE_THRESHOLD


class TesseractEngine:
    """Распознавание текста номерного знака через Tesseract OCR."""

    def __init__(self):
        if config.TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
        self.processor = ImageProcessor()
        self.lang = config.TESSERACT_LANG
        self.psm = config.TESSERACT_PSM
        self.oem = config.TESSERACT_OEM
        self.confidence_threshold = config.OCR_CONFIDENCE_THRESHOLD

    def _build_tesseract_config(self, psm=None) -> str:
        # Примечание: в Tesseract 5 LSTM (--oem 3) задание tessedit_char_whitelist
        # обнуляет conf в image_to_data, поэтому фильтрация символов выполняется
        # в PlateNormalizer и PlateValidator.
        return f"--oem {self.oem} --psm {psm or self.psm}"

    def recognize_single(self, image, strategy_name="raw", frame_id=0, bbox=None, psm=None) -> OCRResult:
        """
        Одна попытка распознавания через Tesseract.
        Возвращает OCRResult.
        """
        start = time.time()
        config_str = self._build_tesseract_config(psm=psm)
        try:
            data = pytesseract.image_to_data(
                image, lang=self.lang, config=config_str,
                output_type=pytesseract.Output.DICT
            )
            texts = []
            confidences = []
            for i, text in enumerate(data["text"]):
                text = text.strip()
                if text:
                    try:
                        conf = float(data["conf"][i])
                    except (ValueError, TypeError):
                        conf = -1.0
                    if conf > 0:
                        texts.append(text)
                        confidences.append(conf)

            # Fallback на image_to_string, если image_to_data не вернул токенов с conf > 0
            if not texts:
                raw_text = pytesseract.image_to_string(
                    image, lang=self.lang, config=config_str
                ).strip()
                raw_text = "".join(c for c in raw_text if c.isalnum())
                if raw_text:
                    texts = [raw_text]
                    confidences = [45.0]

            elapsed = time.time() - start
            if texts:
                full_text = "".join(texts)
                avg_conf = sum(confidences) / len(confidences)
                quality = self._estimate_quality(image)
                return OCRResult(
                    text=full_text,
                    confidence=avg_conf,
                    frame_id=frame_id,
                    bbox=bbox,
                    image_quality=quality,
                    processing_time=elapsed,
                    strategy=strategy_name,
                )
        except Exception as e:
            logger.debug(f"Ошибка Tesseract ({strategy_name}): {e}")
        return OCRResult(strategy=strategy_name, processing_time=time.time() - start)

    @staticmethod
    def _estimate_quality(image) -> float:
        """Оценивает качество изображения (контраст + резкость) в диапазоне [0, 100]."""
        if image is None or image.size == 0:
            return 0.0
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contrast = float(gray.std()) / 128.0
        laplacian = float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 500.0
        return min(1.0, (contrast + laplacian) / 2.0) * 100.0

    def recognize(self, plate_image, frame_id=0, bbox=None) -> list[OCRResult]:
        """
        Выполняет множественные попытки OCR с разной предобработкой.
        Использует быстрый ранний выход для снижения нагрузки на CPU.
        """
        if plate_image is None or plate_image.size == 0:
            return []

        h, w = plate_image.shape[:2]
        is_two_line = (w / max(h, 1)) < 2.2
        psm_mode = 6 if is_two_line else None

        results: list[OCRResult] = []
        raw_gray = self.processor.to_grayscale(plate_image)
        raw_ready = self.processor.add_white_border(self.processor.resize_for_ocr(raw_gray))
        res_raw = self.recognize_single(raw_ready, "raw", frame_id, bbox, psm=psm_mode)
        if res_raw.is_valid:
            results.append(res_raw)

        any_text = bool(res_raw.text)
        for idx, (name, preprocess_fn) in enumerate(self.processor.get_preprocessing_strategies(plate_image)):
            # Если первые 2 попытки (raw + первая стратегия) вообще не нашли текста —
            # пробуем ещё одну и прекращаем (ускорение на фоновых объектах)
            if idx >= 2 and not any_text:
                break
            try:
                processed = preprocess_fn(plate_image)
                res = self.recognize_single(processed, name, frame_id, bbox, psm=psm_mode)
                if res.text:
                    any_text = True
                if res.is_valid:
                    results.append(res)
            except Exception as e:
                logger.debug(f"Ошибка предобработки {name}: {e}")
                continue

        return results
