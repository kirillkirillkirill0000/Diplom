"""
Модуль захвата видеопотока.
Поддерживает два режима: USB-камера и видеофайл.
"""

import cv2
import config


class VideoCapture:
    """Захват кадров с камеры или видеофайла."""

    def __init__(self, source=None):
        if source is not None:
            if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
                self.source = int(source)
                self.mode = "CAMERA"
            else:
                self.source = source
                self.mode = "VIDEO_FILE"
        elif config.VIDEO_SOURCE_MODE == "VIDEO_FILE":
            self.source = config.VIDEO_FILE_PATH
            self.mode = "VIDEO_FILE"
        else:
            self.source = config.CAMERA_INDEX
            self.mode = "CAMERA"
        self.cap = None

    def open(self):
        if self.mode == "CAMERA":
            self.cap = cv2.VideoCapture(self.source)
            if not self.cap.isOpened():
                raise RuntimeError(f"Не удалось открыть камеру: индекс {self.source}")
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            import os
            if not os.path.exists(self.source):
                raise FileNotFoundError(f"Видеофайл не найден: {self.source}")
            self.cap = cv2.VideoCapture(self.source)
            if not self.cap.isOpened():
                raise RuntimeError(f"Не удалось открыть видеофайл: {self.source}")
        return self

    def read(self):
        if self.cap is None:
            raise RuntimeError("Источник видео не открыт. Вызовите open() сначала.")
        ret, frame = self.cap.read()
        if not ret:
            if self.mode == "VIDEO_FILE":
                return None  # Конец файла
            return None
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def is_opened(self):
        return self.cap is not None and self.cap.isOpened()

    def is_file_source(self):
        return self.mode in ("VIDEO_FILE", "CUSTOM") and isinstance(self.source, str)

    def get_fps(self):
        if self.cap is None:
            return config.CAMERA_FPS
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return fps if fps > 0 else config.CAMERA_FPS

    def get_frame_size(self):
        if self.cap is None:
            return config.CAMERA_WIDTH, config.CAMERA_HEIGHT
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    def get_source_info(self):
        return {
            "mode": self.mode,
            "source": self.source,
            "fps": self.get_fps() if self.cap else None,
            "frame_size": self.get_frame_size() if self.cap else None,
        }

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False