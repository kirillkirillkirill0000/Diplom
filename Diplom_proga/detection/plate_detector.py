"""
Детектор номерных знаков (Блок 7).
Классический multi-cue детектор на базе OpenCV:
  1. Blackhat + Sobel-X (выделение тёмных символов на светлой пластине)
  2. Контурный анализ (Canny + горизонтальная морфология)
  3. Поиск светлых прямоугольных областей
  4. Структурный скоринг кандидатов (контраст, плотность штрихов, aspect ratio) + NMS

Архитектура позволяет заменить детектор на YOLO или другую локальную модель
при сохранении интерфейса detect(frame) -> list[(x, y, w, h)].
"""

import cv2
import numpy as np
import config


def _compute_iou(box1: tuple, box2: tuple) -> float:
    """Вычисляет IoU для двух прямоугольников (x, y, w, h)."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    inter = (xi2 - xi1) * (yi2 - yi1)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


class PlateDetector:
    """Обнаружение области номерного знака на кадре."""

    def __init__(self, min_width=None, max_width=None,
                 min_height=None, max_height=None,
                 min_aspect=None, max_aspect=None):
        self.min_width = min_width or config.PLATE_MIN_WIDTH
        self.max_width = max_width or config.PLATE_MAX_WIDTH
        self.min_height = min_height or config.PLATE_MIN_HEIGHT
        self.max_height = max_height or config.PLATE_MAX_HEIGHT
        self.min_aspect = min_aspect or config.PLATE_MIN_ASPECT_RATIO
        self.max_aspect = max_aspect or config.PLATE_MAX_ASPECT_RATIO
        self.two_line_min_aspect = getattr(config, "PLATE_TWO_LINE_MIN_ASPECT", 1.3)

    def detect(self, frame) -> list[tuple[int, int, int, int]]:
        """
        Обнаруживает номерные знаки на кадре (включая электромобили с зелёным шрифтом,
        жёлтые номера такси и двухстрочные номера грузовиков/автобусов/прицепов).
        Возвращает список (x, y, w, h) в координатах исходного кадра.
        """
        if frame is None or frame.size == 0:
            return []

        orig_h, orig_w = frame.shape[:2]
        # На HD/FullHD кадрах выполняем быстрый поиск на масштабе 0.5x (в 4 раза быстрее),
        # а вырезание номера в extract_plate_region всегда идёт из исходного HD-кадра.
        scale = 1.0
        work = frame
        if orig_w >= 960:
            scale = 0.5
            work = cv2.resize(frame, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)

        h_frame, w_frame = work.shape[:2]
        if len(work.shape) == 3:
            gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
            # min(B, G, R) усиливает зелёный (электромобили) и красный шрифт на белом фоне,
            # а обычный gray отлично сохраняет контраст жёлтых номеров такси
            min_chan = np.min(work, axis=2)
        else:
            gray = work
            min_chan = work

        raw_candidates: list[tuple[int, int, int, int]] = []
        raw_candidates.extend(self._detect_blackhat_sobel(gray, w_frame))
        if len(work.shape) == 3:
            raw_candidates.extend(self._detect_blackhat_sobel(min_chan, w_frame))
        raw_candidates.extend(self._detect_contours(gray))
        raw_candidates.extend(self._detect_white_regions(gray))

        boxes = self._filter_rank_nms(raw_candidates, gray, min_chan, w_frame, h_frame)[:3]
        if scale != 1.0:
            inv = 1.0 / scale
            scaled_boxes = []
            for x, y, w, h in boxes:
                sx = max(0, int(x * inv))
                sy = max(0, int(y * inv))
                sw = min(orig_w - sx, int(w * inv))
                sh = min(orig_h - sy, int(h * inv))
                if sw > 0 and sh > 0:
                    scaled_boxes.append((sx, sy, sw, sh))
            return scaled_boxes
        return boxes

    def _detect_blackhat_sobel(self, gray: np.ndarray, w_frame: int) -> list[tuple[int, int, int, int]]:
        """Метод 1: Blackhat + Sobel-X для выделения текстуры символов номера."""
        kw = max(13, min(25, (w_frame // 40) | 1))
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 5))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)

        grad_x = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3)
        grad_x = np.absolute(grad_x)
        max_val = grad_x.max()
        if max_val > 0:
            grad_x = (255 * grad_x / max_val).astype(np.uint8)
        else:
            return []

        blurred = cv2.GaussianBlur(grad_x, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 3))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        closed = cv2.erode(closed, None, iterations=1)
        closed = cv2.dilate(closed, None, iterations=1)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [cv2.boundingRect(c) for c in contours]

    def _detect_contours(self, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Метод 2: Canny + горизонтальная морфология."""
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        results: list[tuple[int, int, int, int]] = []
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))

        for low, high in [(50, 150), (100, 200)]:
            edges = cv2.Canny(blurred, low, high)
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                results.append(cv2.boundingRect(c))
        return results

    def _detect_white_regions(self, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Метод 3: Поиск светлых прямоугольных областей (фон номерной пластины)."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        results: list[tuple[int, int, int, int]] = []
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 5))

        for thresh_val in (155, 185):
            _, thresh = cv2.threshold(enhanced, thresh_val, 255, cv2.THRESH_BINARY)
            closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                results.append(cv2.boundingRect(c))
        return results

    def _effective_limits(self, w_frame: int, h_frame: int) -> tuple[int, int, int, int]:
        """Адаптирует минимальные размеры под разрешение входного кадра."""
        eff_min_w = min(self.min_width, max(35, int(w_frame * 0.055)))
        eff_min_h = min(self.min_height, max(11, int(h_frame * 0.025)))
        eff_max_w = max(self.max_width, int(w_frame * 0.90))
        eff_max_h = max(self.max_height, int(h_frame * 0.45))
        return eff_min_w, eff_max_w, eff_min_h, eff_max_h

    def _score_plate_candidate(self, gray: np.ndarray, x: int, y: int, w: int, h: int,
                               w_frame: int, h_frame: int) -> float:
        """
        Оценивает структурную похожесть области на номерной знак:
        - плотность вертикальных штрихов (Sobel-X)
        - контраст внутри области
        - близость aspect ratio к 4.6 (стандарт 520x110 мм)
        - число переходов яркости в средней строке (символы)
        """
        roi = gray[y:y + h, x:x + w]
        if roi.size == 0:
            return 0.0

        std_val = float(roi.std())
        if std_val < 16.0:
            return 0.0

        # Плотность вертикальных границ (символы создают резкие вертикальные перепады)
        sobel_x = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
        edge_energy = float(np.mean(np.abs(sobel_x)))
        if edge_energy < 10.0:
            return 0.0

        # Переходы яркости вдоль центральной полосы (имитация штрихов символов)
        mid_band = roi[int(h * 0.25):max(int(h * 0.75), int(h * 0.25) + 1), :]
        profile = mid_band.mean(axis=0)
        mean_p = profile.mean()
        transitions = int(np.sum(np.diff((profile > mean_p).astype(np.int8)) != 0))
        if transitions < 6:
            return 0.0

        aspect = w / h
        if aspect >= self.min_aspect:
            aspect_score = max(0.0, 1.0 - abs(aspect - 4.6) / 2.8)
        else:
            # Двухстрочные номера (грузовые, автобусы, прицепы) имеют aspect ~1.4-2.0
            if std_val < 24.0 or edge_energy < 15.0:
                return 0.0
            aspect_score = max(0.0, 0.75 - abs(aspect - 1.65) / 1.2)
        contrast_score = min(1.0, std_val / 65.0)
        edge_score = min(1.0, edge_energy / 45.0)
        trans_score = min(1.0, transitions / 18.0)

        # Лёгкий приоритет объектам не у самого верхнего края неба
        center_y_norm = (y + h / 2.0) / max(h_frame, 1)
        pos_score = 0.5 + 0.5 * center_y_norm

        return (
            0.30 * edge_score
            + 0.25 * aspect_score
            + 0.20 * contrast_score
            + 0.15 * trans_score
            + 0.10 * pos_score
        )

    def _filter_rank_nms(self, candidates: list[tuple[int, int, int, int]],
                         gray: np.ndarray, min_chan: np.ndarray,
                         w_frame: int, h_frame: int) -> list[tuple[int, int, int, int]]:
        """Фильтрация по размерам/структуре, ранжирование и NMS-дедупликация."""
        min_w, max_w, min_h, max_h = self._effective_limits(w_frame, h_frame)
        seen: set[tuple[int, int, int, int]] = set()
        scored: list[tuple[int, int, int, int, float]] = []

        for x, y, w, h in candidates:
            x = max(0, x)
            y = max(0, y)
            w = min(w, w_frame - x)
            h = min(h, h_frame - y)
            if w <= 0 or h <= 0:
                continue

            key = (x // 8, y // 8, w // 8, h // 8)
            if key in seen:
                continue
            seen.add(key)

            if not (min_w <= w <= max_w and min_h <= h <= max_h):
                continue
            aspect = w / h
            if not (self.two_line_min_aspect <= aspect <= self.max_aspect):
                continue

            score = self._score_plate_candidate(gray, x, y, w, h, w_frame, h_frame)
            if min_chan is not gray:
                score = max(score, self._score_plate_candidate(min_chan, x, y, w, h, w_frame, h_frame))
            if score > 0.25:
                scored.append((x, y, w, h, score))

        scored.sort(key=lambda item: item[4], reverse=True)

        # Non-Maximum Suppression
        kept: list[tuple[int, int, int, int]] = []
        for x, y, w, h, _ in scored:
            box = (x, y, w, h)
            if any(_compute_iou(box, k) > 0.40 for k in kept):
                continue
            kept.append(box)
        return kept

    @staticmethod
    def _has_by_flag(crop: np.ndarray) -> bool:
        """Проверяет наличие цветного флага/секции BY в левой части пластины."""
        if crop is None or crop.size == 0 or len(crop.shape) < 3:
            return False
        h, w = crop.shape[:2]
        if w < 30 or h < 10:
            return False
        left_strip = crop[:, :max(1, int(w * 0.16))]
        hsv = cv2.cvtColor(left_strip, cv2.COLOR_BGR2HSV)
        # Красный (верх флага) или зелёный (низ флага / надпись BY)
        red_mask = ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 165)) & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 50)
        green_mask = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 50)
        ratio = (np.count_nonzero(red_mask) + np.count_nonzero(green_mask)) / max(left_strip.shape[0] * left_strip.shape[1], 1)
        return ratio > 0.04

    @staticmethod
    def _deskew_plate(crop: np.ndarray) -> np.ndarray:
        """Выравнивает перспективу / наклон номерного знака."""
        if crop is None or crop.size == 0:
            return crop
        h, w = crop.shape[:2]
        if w < 40 or h < 12:
            return crop

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Добавляем чёрную рамку, чтобы контур не обрезался на границах кропа
        padded = cv2.copyMakeBorder(binary, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
        contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return crop

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < (w * h * 0.20):
            return crop

        # 1. Пробуем коррекцию перспективы по 4 углам светлой пластины
        peri = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, 0.03 * peri, True)
        if len(approx) == 4:
            pts = (approx.reshape(4, 2) - 10).astype(np.float32)
            s = pts.sum(axis=1)
            d = np.diff(pts, axis=1)
            rect_pts = np.array([
                pts[np.argmin(s)],
                pts[np.argmin(d)],
                pts[np.argmax(s)],
                pts[np.argmax(d)],
            ], dtype=np.float32)
            rw = int(max(np.linalg.norm(rect_pts[0] - rect_pts[1]),
                         np.linalg.norm(rect_pts[2] - rect_pts[3])))
            rh = int(max(np.linalg.norm(rect_pts[0] - rect_pts[3]),
                         np.linalg.norm(rect_pts[1] - rect_pts[2])))
            if rw >= 40 and rh >= 12 and 2.0 <= (rw / rh) <= 7.0:
                dst = np.array([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], dtype=np.float32)
                M = cv2.getPerspectiveTransform(rect_pts, dst)
                return cv2.warpPerspective(crop, M, (rw, rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        # 2. Fallback: выравнивание угла наклона по minAreaRect
        (cx, cy), (rw, rh), angle = cv2.minAreaRect(largest)
        if rw < rh:
            rw, rh = rh, rw
        while angle > 45:
            angle -= 90
        while angle < -45:
            angle += 90

        if 1.5 <= abs(angle) <= 25.0 and rw > 30 and rh > 10:
            rot_mat = cv2.getRotationMatrix2D((cx - 10, cy - 10), angle, 1.0)
            rotated = cv2.warpAffine(crop, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            x1 = max(0, int((cx - 10) - rw / 2 + 2))
            y1 = max(0, int((cy - 10) - rh / 2 + 2))
            x2 = min(w, int((cx - 10) + rw / 2 - 2))
            y2 = min(h, int((cy - 10) + rh / 2 - 2))
            if x2 - x1 > 20 and y2 - y1 > 8:
                return rotated[y1:y2, x1:x2]
        return crop

    @staticmethod
    def _trim_dark_frame(crop: np.ndarray) -> np.ndarray:
        """Обрезает тёмную пластиковую рамку вокруг светлой пластины номера."""
        if crop is None or crop.size == 0:
            return crop
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        row_bright = gray.mean(axis=1)
        col_bright = gray.mean(axis=0)
        r_thr = max(85.0, float(row_bright.max()) * 0.55)
        c_thr = max(85.0, float(col_bright.max()) * 0.55)
        ys = np.where(row_bright >= r_thr)[0]
        xs = np.where(col_bright >= c_thr)[0]
        if len(ys) > 6 and len(xs) > 15:
            return crop[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        return crop

    def extract_plate_region(self, frame, bbox, padding=10, trim_by=None):
        """
        Вырезает область номерного знака из кадра с выравниванием наклона/перспективы,
        обрезкой внешней рамки и секции BY.
        """
        x, y, w, h = bbox[:4]
        h_frame, w_frame = frame.shape[:2]
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(w_frame, x + w + padding)
        y2 = min(h_frame, y + h + padding)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return crop

        crop = self._deskew_plate(crop)
        crop = self._trim_dark_frame(crop)
        if crop.size == 0:
            return crop

        ch, cw = crop.shape[:2]
        is_single_line = (cw / max(ch, 1)) >= 2.2
        should_trim = (
            is_single_line and (self._has_by_flag(crop) or (cw / max(ch, 1) > 3.7))
            if trim_by is None else bool(trim_by)
        )
        if should_trim:
            left_crop = int(cw * 0.13)
            if cw - left_crop > 30:
                crop = crop[:, left_crop:]
        return crop
