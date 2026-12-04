"""
Предобработка изображений номерного знака для повышения качества OCR.
Множественные стратегии предобработки для разных условий освещения.
"""

import cv2
import numpy as np
import config


class ImageProcessor:
    """Предобработка изображений для OCR."""

    @staticmethod
    def to_grayscale(image):
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image.copy()

    @staticmethod
    def resize_for_ocr(image, target_height=110):
        """Масштабирует изображение до target_height для стабильного OCR."""
        h, w = image.shape[:2]
        if h == 0:
            return image
        if h >= target_height:
            return image
        scale = target_height / h
        new_w = max(1, int(w * scale))
        return cv2.resize(image, (new_w, target_height), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def add_white_border(image, border=14):
        """Добавляет белую рамку вокруг номера (улучшает сегментацию краёв в Tesseract)."""
        value = (255, 255, 255) if len(image.shape) == 3 else 255
        return cv2.copyMakeBorder(
            image, border, border, border, border,
            cv2.BORDER_CONSTANT, value=value
        )

    @staticmethod
    def denoise(image):
        gray = ImageProcessor.to_grayscale(image)
        return cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)

    @staticmethod
    def clahe_enhance(image):
        gray = ImageProcessor.to_grayscale(image)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    @staticmethod
    def adaptive_threshold(image):
        gray = ImageProcessor.to_grayscale(image)
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, config.PREPROCESS_ADAPTIVE_BLOCK_SIZE,
            config.PREPROCESS_ADAPTIVE_C
        )

    @staticmethod
    def otsu_threshold(image):
        gray = ImageProcessor.to_grayscale(image)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    @staticmethod
    def sharpen(image):
        gray = ImageProcessor.to_grayscale(image)
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        return cv2.filter2D(gray, -1, kernel)

    @staticmethod
    def morphological_cleanup(image):
        gray = ImageProcessor.to_grayscale(image)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    @staticmethod
    def correct_perspective(image):
        """
        Коррекция перспективы номерного знака по 4-точечному контуру.
        """
        gray = ImageProcessor.to_grayscale(image)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return image
        largest = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(np.float32)
            rect = ImageProcessor._order_points(pts)
            w = int(max(np.linalg.norm(rect[0] - rect[1]), np.linalg.norm(rect[2] - rect[3])))
            h = int(max(np.linalg.norm(rect[0] - rect[3]), np.linalg.norm(rect[1] - rect[2])))
            if w < 10 or h < 10:
                return image
            dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(rect, dst)
            return cv2.warpPerspective(image, M, (w, h))
        return image

    @staticmethod
    def _order_points(pts):
        """Упорядочивает 4 точки: top-left, top-right, bottom-right, bottom-left."""
        s = pts.sum(axis=1)
        d = np.diff(pts, axis=1)
        rect = np.zeros((4, 2), dtype=np.float32)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        rect[1] = pts[np.argmin(d)]
        rect[3] = pts[np.argmax(d)]
        return rect

    @staticmethod
    def gamma_correction(image, gamma=1.5):
        gray = ImageProcessor.to_grayscale(image)
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(gray, table)

    @staticmethod
    def min_channel_gray(image):
        """
        Извлекает минимальный цветовой канал min(B, G, R).
        Превращает зелёные символы электромобилей и цветные спецномера в чёткий тёмный текст.
        """
        if len(image.shape) == 3:
            return np.min(image, axis=2)
        return image.copy()

    @staticmethod
    def analyze_lighting(image) -> str:
        """
        Оценивает условия освещённости / погоды кадра:
        LOW_LIGHT (темно), GLARE (засвет/блик), LOW_CONTRAST (туман/дождь), NORMAL.
        """
        if image is None or image.size == 0:
            return "NORMAL"
        gray = ImageProcessor.to_grayscale(image)
        mean_val = float(gray.mean())
        std_val = float(gray.std())
        overexposed_ratio = float(np.mean(gray > 242))
        if mean_val < 70.0:
            return "LOW_LIGHT"
        if overexposed_ratio > 0.35 or mean_val > 210.0:
            return "GLARE"
        if std_val < 22.0:
            return "LOW_CONTRAST"
        return "NORMAL"

    @staticmethod
    def has_colored_text(image) -> bool:
        """Проверяет, есть ли цветные символы (например, зелёный шрифт электромобилей)."""
        if image is None or image.size == 0 or len(image.shape) < 3:
            return False
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # Зелёный диапазон (электромобили) с заметной насыщенностью
        green = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 40)
        return float(np.mean(green)) > 0.03

    def get_preprocessing_strategies(self, image=None):
        """
        Адаптивный набор стратегий предобработки под разные условия освещения,
        погоды и типы номерных знаков (в т.ч. электромобили и плохое освещение).
        """
        def _otsu(img):
            resized = self.resize_for_ocr(self.to_grayscale(img))
            blurred = cv2.GaussianBlur(resized, (3, 3), 0)
            return self.add_white_border(self.otsu_threshold(blurred))

        def _adaptive(img):
            resized = self.resize_for_ocr(self.to_grayscale(img))
            return self.add_white_border(self.adaptive_threshold(resized))

        def _clahe_otsu(img):
            resized = self.resize_for_ocr(self.to_grayscale(img))
            enhanced = self.clahe_enhance(resized)
            return self.add_white_border(self.otsu_threshold(enhanced))

        def _sharpen_otsu(img):
            resized = self.resize_for_ocr(self.to_grayscale(img))
            sharp = self.sharpen(resized)
            return self.add_white_border(self.otsu_threshold(sharp))

        def _min_channel_otsu(img):
            mc = self.min_channel_gray(img)
            resized = self.resize_for_ocr(mc)
            enhanced = self.clahe_enhance(resized)
            return self.add_white_border(self.otsu_threshold(enhanced))

        def _low_light_gamma(img):
            g = self.gamma_correction(img, gamma=1.8)
            resized = self.resize_for_ocr(g)
            enhanced = self.clahe_enhance(resized)
            return self.add_white_border(self.otsu_threshold(enhanced))

        strategies = [
            ("otsu", _otsu),
            ("adaptive", _adaptive),
            ("clahe", _clahe_otsu),
            ("sharpen", _sharpen_otsu),
        ]

        if image is not None and image.size > 0:
            if self.has_colored_text(image):
                strategies.insert(0, ("min_channel", _min_channel_otsu))
            lighting = self.analyze_lighting(image)
            if lighting in ("LOW_LIGHT", "LOW_CONTRAST"):
                strategies.insert(1, ("low_light", _low_light_gamma))
        return strategies
