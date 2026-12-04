"""
Режим отладки (Блок 30).
Наложение отладочной информации на кадр.
"""

import cv2
import time


class DebugOverlay:
    """Отображение отладочной информации на видео."""

    def __init__(self, enabled=False):
        self.enabled = enabled
        self._fps_counter = 0
        self._fps_time = time.time()
        self._fps = 0

    def toggle(self):
        self.enabled = not self.enabled

    def draw(self, frame, system_state=None):
        """
        Рисует отладочную информацию, рамки кандидатов и линию направления на кадре.
        system_state: словарь с текущим состоянием системы.
        """
        if not self.enabled or frame is None:
            return frame

        system_state = system_state or {}
        frame = frame.copy()
        self._update_fps()

        h, w = frame.shape[:2]

        # Виртуальная линия направления (если передана)
        line_y = system_state.get("line_y")
        if line_y is not None and 0 < line_y < h:
            cv2.line(frame, (0, line_y), (w, line_y), (255, 200, 0), 1, cv2.LINE_AA)
            cv2.putText(frame, "LINE", (w - 55, max(15, line_y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1, cv2.LINE_AA)

        # Рамки отслеживаемых кандидатов
        for box_info in system_state.get("tracked_boxes", []):
            x, y, bw, bh = box_info["bbox"]
            tid = box_info.get("track_id", 0)
            confirmed = box_info.get("confirmed", False)
            box_color = (0, 255, 0) if confirmed else (0, 200, 255)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), box_color, 2)
            label = f"ID:{tid}"
            if box_info.get("plate"):
                label += f" {box_info['plate']}"
            cv2.putText(frame, label, (x, max(15, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1, cv2.LINE_AA)

        # Полупрозрачная панель состояния
        overlay = frame.copy()
        panel_h = min(h - 10, 380)
        panel_w = min(w - 10, 350)
        cv2.rectangle(overlay, (5, 5), (5 + panel_w, 5 + panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        y = 25
        lh = 22
        color = (0, 255, 0)
        white = (255, 255, 255)

        self._put_text(frame, f"FPS: {self._fps}", 10, y, color); y += lh
        self._put_text(frame, f"Frame: {system_state.get('frame_count', 0)}", 10, y, white); y += lh
        y += 6

        detections = system_state.get("detections", 0)
        self._put_text(frame, f"Vehicles detected: {detections}", 10, y, color); y += lh
        y += 6

        candidate = system_state.get("candidate_plate")
        if candidate:
            self._put_text(frame, f"Plate candidate: {candidate}", 10, y, (0, 200, 255)); y += lh
        else:
            self._put_text(frame, "Plate candidate: -", 10, y, (130, 130, 130)); y += lh

        conf = system_state.get("ocr_confidence", 0)
        self._put_text(frame, f"OCR confidence: {conf:.0f}%", 10, y, white); y += lh

        obs_count = system_state.get("observations", 0)
        self._put_text(frame, f"Observations: {obs_count}", 10, y, white); y += lh
        y += 6

        best = system_state.get("best_hypothesis")
        if best:
            self._put_text(frame, f"Best hypothesis: {best}", 10, y, (0, 200, 255)); y += lh

        score = system_state.get("score", 0)
        self._put_text(frame, f"Score: {score:.1f}", 10, y, white); y += lh
        y += 6

        status = system_state.get("status", "IDLE")
        status_color = (0, 255, 255) if status in ("STABILIZING", "SEARCHING") else color
        self._put_text(frame, f"Status: {status}", 10, y, status_color); y += lh

        lighting = system_state.get("lighting")
        if lighting:
            lcolor = (0, 200, 255) if lighting != "NORMAL" else white
            self._put_text(frame, f"Lighting: {lighting}", 10, y, lcolor); y += lh

        gate = system_state.get("gate")
        if gate:
            g_open = gate.get("is_open", False)
            gcolor = (0, 255, 0) if g_open else (0, 140, 255)
            gtext = f"Gate: {gate.get('label', 'CLOSED')}"
            self._put_text(frame, gtext, 10, y, gcolor); y += lh

        access = system_state.get("access")
        if access is not None:
            acolor = (0, 255, 0) if access else (0, 0, 255)
            atext = "ALLOWED" if access else "DENIED"
            self._put_text(frame, f"Access: {atext}", 10, y, acolor); y += lh

        if system_state.get("passage_confirmed"):
            self._put_text(frame, "PASSAGE CONFIRMED", 10, y + 8, (0, 255, 0)); y += lh

        direction = system_state.get("direction")
        if direction and direction != "UNKNOWN":
            self._put_text(frame, f"Direction: {direction}", 10, y + 10, (255, 255, 0))

        return frame

    def _put_text(self, frame, text, x, y, color):
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    def _update_fps(self):
        self._fps_counter += 1
        now = time.time()
        elapsed = now - self._fps_time
        if elapsed >= 1.0:
            self._fps = self._fps_counter
            self._fps_counter = 0
            self._fps_time = now
