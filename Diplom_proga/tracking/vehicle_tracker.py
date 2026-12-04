"""
Трекер транспортных средств (Блок 28).
Отслеживает автомобили между кадрами: bbox, center, timestamp.
Архитектура позволяет заменить на более продвинутый tracker.
"""

import time
import numpy as np
import config


def compute_iou(box1, box2):
    """IoU двух прямоугольников (x, y, w, h)."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    intersection = (xi2 - xi1) * (yi2 - yi1)
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0.0


class TrackedVehicle:
    """Один отслеживаемый объект."""

    def __init__(self, bbox, track_id):
        self.bbox = bbox
        self.track_id = track_id
        self.disappeared = 0
        self.plates = []
        self.best_plate = None
        self.best_score = 0
        self.event_created = False
        self.created_at = time.time()
        self.last_seen_at = time.time()
        # Центр bbox
        self.center_x = bbox[0] + bbox[2] / 2
        self.center_y = bbox[1] + bbox[3] / 2
        # История центров для направления
        self.center_history = [(self.center_x, self.center_y, self.last_seen_at)]

    def update(self, bbox):
        self.bbox = bbox
        self.disappeared = 0
        self.last_seen_at = time.time()
        self.center_x = bbox[0] + bbox[2] / 2
        self.center_y = bbox[1] + bbox[3] / 2
        self.center_history.append((self.center_x, self.center_y, self.last_seen_at))
        # Ограничиваем историю
        if len(self.center_history) > 100:
            self.center_history = self.center_history[-50:]

    def add_plate(self, plate, score=0, confidence=0):
        self.plates.append((plate, score, confidence))
        if score > self.best_score:
            self.best_score = score
            self.best_plate = plate

    @property
    def total_frames(self):
        return len(self.center_history)

    def get_movement_vector(self):
        """Возвращает вектор движения (dx, dy) за последние N кадров."""
        if len(self.center_history) < 2:
            return 0, 0
        first = self.center_history[0]
        last = self.center_history[-1]
        dx = last[0] - first[0]
        dy = last[1] - first[1]
        return dx, dy


class VehicleTracker:
    """Трекер ТС на основе IoU. Заменяемый — тот же интерфейс detect()."""

    def __init__(self, iou_threshold=None, max_disappeared=None):
        self.iou_threshold = iou_threshold or config.TRACKER_IOU_THRESHOLD
        self.max_disappeared = max_disappeared or config.TRACKER_MAX_DISAPPEARED_FRAMES
        self.next_id = 0
        self.tracked = {}
        self.completed_tracks = {}  # Завершённые треки (для истории)

    def update(self, detections):
        """
        Обновляет треки на основе новых детекций.
        detections: список (x, y, w, h)
        Возвращает словарь {track_id: TrackedVehicle}.
        """
        if not detections:
            self._age_tracks()
            return self.tracked

        if not self.tracked:
            for bbox in detections:
                self._register(bbox)
            return self.tracked

        track_ids = list(self.tracked.keys())
        track_bboxes = [self.tracked[tid].bbox for tid in track_ids]

        iou_matrix = np.zeros((len(track_bboxes), len(detections)))
        for i, tbox in enumerate(track_bboxes):
            for j, dbox in enumerate(detections):
                iou_matrix[i, j] = compute_iou(tbox, dbox)

        matched_tracks = set()
        matched_detections = set()

        while True:
            if iou_matrix.size == 0:
                break
            max_iou = np.max(iou_matrix)
            if max_iou < self.iou_threshold:
                break
            idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            track_idx, det_idx = idx
            track_id = track_ids[track_idx]
            self.tracked[track_id].update(detections[det_idx])
            matched_tracks.add(track_idx)
            matched_detections.add(det_idx)
            iou_matrix[track_idx, :] = 0
            iou_matrix[:, det_idx] = 0

        for i in range(len(track_ids)):
            if i not in matched_tracks:
                tid = track_ids[i]
                self.tracked[tid].disappeared += 1
                if self.tracked[tid].disappeared > self.max_disappeared:
                    self.completed_tracks[tid] = self.tracked[tid]
                    del self.tracked[tid]

        for j in range(len(detections)):
            if j not in matched_detections:
                self._register(detections[j])

        return self.tracked

    def _age_tracks(self):
        """Увеличивает счётчик пропажи для всех треков."""
        for tid in list(self.tracked.keys()):
            self.tracked[tid].disappeared += 1
            if self.tracked[tid].disappeared > self.max_disappeared:
                self.completed_tracks[tid] = self.tracked[tid]
                del self.tracked[tid]

    def _register(self, bbox):
        vehicle = TrackedVehicle(bbox, self.next_id)
        self.tracked[self.next_id] = vehicle
        self.next_id += 1

    def get_active_tracks(self):
        return {tid: v for tid, v in self.tracked.items() if v.disappeared == 0}

    def get_completed_tracks(self):
        return self.completed_tracks

    def clear_completed(self):
        self.completed_tracks.clear()