"""
Главный модуль системы контроля проезда транспортных средств.
Реализует высокоскоростной неблокирующий конвейер КПП:
  Поток захвата/трекинга (нативный FPS камеры, без фризов видео) +
  Фоновый OCR-воркер с параллельным Tesseract ->
  Нормализация и валидация (все типы номеров РБ) ->
  Межкадровый консенсус и взвешенная оценка ->
  Управление шлагбаумом (GateController) и учёт времени на территории (parking_sessions) ->
  Локальный веб-интерфейс 127.0.0.1:5000.
"""

import cv2
import time
import os
import sys
import queue
import threading
import logging
from datetime import datetime
import config
from camera.capture import VideoCapture
from detection.plate_detector import PlateDetector
from ocr.tesseract_engine import TesseractEngine
from filtering.normalizer import PlateNormalizer
from filtering.validator import PlateValidator
from filtering.stabilizer import PlateStabilizer
from preprocessing.image_processor import ImageProcessor
from tracking.vehicle_tracker import VehicleTracker
from tracking.direction import DirectionDetector
from access.access_controller import AccessController, AccessDecision
from access.gate_controller import GateController
from database.database import Database
from models import PassageEvent
from debug_overlay import DebugOverlay

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(config.LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logging.getLogger("werkzeug").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


class VehicleAccessSystem:
    """Автономный комплекс контроля проезда транспортных средств (режим КПП / парковки)."""

    def __init__(self, video_source=None, debug=None, headless=False):
        self.capture = VideoCapture(video_source)
        self.detector = PlateDetector()
        self.ocr_engine = TesseractEngine()
        self.normalizer = PlateNormalizer()
        self.validator = PlateValidator()
        self.stabilizer = PlateStabilizer()
        self.tracker = VehicleTracker()
        self.direction_detector = DirectionDetector()
        self.db = Database()
        self.access_ctrl = AccessController(self.db)
        self.gate = GateController()
        self.debug = DebugOverlay(enabled=debug if debug is not None else config.DEBUG_MODE)
        self.headless = headless

        self.running = False
        self.frame_count = 0
        self.latest_frame = None
        self.latest_result = None
        self.system_state = {}
        self._cooldown_cache: dict[str, float] = {}
        self._empty_ocr_streak: dict[int, int] = {}
        self._ocr_backoff_until: dict[int, float] = {}
        self._line_initialized = False
        self._frame_skip = max(1, getattr(config, "FRAME_SKIP", 1))
        self._skip_counter = 0

        self._state_lock = threading.Lock()
        self._ocr_queue: queue.Queue = queue.Queue(maxsize=1)
        self._worker_thread: threading.Thread | None = None

        os.makedirs(config.IMAGES_DIR, exist_ok=True)

    def _prepare_detection_step(self, frame) -> tuple[list, list[tuple[int, object]]]:
        """Обновляет детекцию, трекер и базовое состояние кадра (быстро, без OCR)."""
        h, w = frame.shape[:2]
        if not self._line_initialized:
            self.direction_detector.set_line_from_frame(h, config.DIRECTION_LINE_RATIO)
            self._line_initialized = True

        detections = self.detector.detect(frame)

        with self._state_lock:
            tracks = self.tracker.update(detections)
            active_tracks = [(tid, v) for tid, v in tracks.items() if v.disappeared == 0]
            tracked_boxes = [
                {
                    "track_id": tid,
                    "bbox": v.bbox,
                    "confirmed": v.event_created,
                    "plate": v.best_plate,
                }
                for tid, v in active_tracks
            ]
            gate_state = self.gate.get_state()
            self.system_state.update({
                "frame_count": self.frame_count,
                "detections": len(detections),
                "lighting": ImageProcessor.analyze_lighting(frame),
                "line_y": self.direction_detector.line_y if config.DIRECTION_ENABLED else None,
                "tracked_boxes": tracked_boxes,
                "gate": gate_state,
            })
            if not active_tracks:
                self.system_state["status"] = "SEARCHING"
                self.system_state["candidate_plate"] = None
                self.system_state["observations"] = 0

        return detections, active_tracks

    def _process_track_ocr(self, frame, frame_id: int, tid: int, vehicle,
                           plate_crop) -> None:
        """Выполняет OCR, нормализацию, валидацию и стабилизацию для одного трека."""
        t_start = time.time()
        try:
            ocr_results = self.ocr_engine.recognize(
                plate_crop, frame_id=frame_id, bbox=vehicle.bbox
            )
        except Exception as e:
            logger.error(f"Ошибка OCR на кадре {frame_id}: {e}")
            return

        with self._state_lock:
            valid_in_frame = 0
            for res in ocr_results:
                clean = self.normalizer.full_normalize(res.text)
                if self.validator.is_valid_format(clean):
                    valid_in_frame += 1
                    self.stabilizer.add_observation(
                        tid,
                        clean,
                        confidence=res.confidence,
                        quality=res.image_quality,
                        strategy=res.strategy,
                        frame_id=frame_id,
                    )
                    self.system_state["candidate_plate"] = clean
                    self.system_state["ocr_confidence"] = res.confidence

            if valid_in_frame == 0:
                streak = self._empty_ocr_streak.get(tid, 0) + 1
                self._empty_ocr_streak[tid] = streak
                if streak >= 3:
                    self._ocr_backoff_until[tid] = time.time() + 0.8
            else:
                self._empty_ocr_streak[tid] = 0

            obs_window = self.stabilizer._get_window_observations(tid)
            self.system_state["observations"] = len(obs_window)

            best_hyp = self.stabilizer.get_best_hypothesis(tid)
            if best_hyp:
                self.system_state["best_hypothesis"] = best_hyp["plate"]
                self.system_state["score"] = best_hyp["score"]

            plate, score, count = self.stabilizer.is_stable(tid)
            if not plate:
                elapsed_wait = time.time() - vehicle.created_at
                if elapsed_wait >= config.MAX_RECOGNITION_WAIT_SEC and len(obs_window) > 0:
                    self._record_uncertain(
                        frame, plate_crop, tid, vehicle, best_hyp, time.time() - t_start
                    )
                else:
                    self.system_state["status"] = "STABILIZING" if obs_window else "SEARCHING"
                return

            self.system_state["status"] = "STABLE"

            if self._is_duplicate(plate):
                vehicle.event_created = True
                vehicle.best_plate = plate
                self.system_state["status"] = "DUPLICATE"
                return

            confirmed_plate, final_score, _ = self.stabilizer.confirm_passage(tid)
            if not confirmed_plate:
                return

            details = self.stabilizer.get_last_details(tid)
            avg_conf = details.get("avg_confidence", self.system_state.get("ocr_confidence", 0.0))
            direction = (
                self.direction_detector.detect_direction(vehicle)
                if config.DIRECTION_ENABLED else "UNKNOWN"
            )
            vehicle.event_created = True
            vehicle.add_plate(confirmed_plate, final_score, avg_conf)

        self._finalize_passage(
            frame=frame,
            plate_crop=plate_crop,
            plate=confirmed_plate,
            confidence=avg_conf,
            score=final_score,
            direction=direction,
            processing_time=time.time() - t_start,
        )

    def process_frame(self, frame) -> None:
        """Синхронный шаг обработки кадра (для видеофайлов и тестов)."""
        if frame is None or frame.size == 0:
            return

        _, active_tracks = self._prepare_detection_step(frame)
        if not active_tracks:
            with self._state_lock:
                self._handle_completed_tracks()
                self.stabilizer.cleanup_expired()
            return

        now_ts = time.time()
        processed_any = False
        for tid, vehicle in active_tracks[:2]:
            if vehicle.event_created:
                self.system_state["status"] = "CONFIRMED"
                self.system_state["best_hypothesis"] = vehicle.best_plate
                continue
            if now_ts < self._ocr_backoff_until.get(tid, 0.0) or processed_any:
                continue

            processed_any = True
            plate_crop = self.detector.extract_plate_region(frame, vehicle.bbox)
            if plate_crop is not None and plate_crop.size > 0:
                self._process_track_ocr(frame, self.frame_count, tid, vehicle, plate_crop)

        with self._state_lock:
            self._handle_completed_tracks()
            self.stabilizer.cleanup_expired()

    def _ocr_worker_loop(self) -> None:
        """Фоновый поток OCR для живой камеры (не тормозит видеопоток)."""
        while self.running:
            try:
                task = self._ocr_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                frame, frame_id, tid, vehicle, plate_crop = task
                if not vehicle.event_created:
                    self._process_track_ocr(frame, frame_id, tid, vehicle, plate_crop)
            except Exception as e:
                logger.error(f"Ошибка фонового OCR-воркера: {e}")
            finally:
                self._ocr_queue.task_done()

    def _finalize_passage(self, frame, plate_crop, plate: str, confidence: float,
                          score: float, direction: str, processing_time: float) -> None:
        """Выполняет проверку доступа, управляет шлагбаумом и сохраняет PassageEvent."""
        img_path, plate_path = self._save_photos(frame, plate_crop, plate)

        try:
            decision = self.access_ctrl.check_access(plate)
        except Exception as e:
            logger.error(f"Критическая ошибка AccessController для {plate}: {e}")
            decision = AccessDecision(AccessDecision.SYSTEM_ERROR, str(e))

        validation = self.validator.validate(plate)
        plate_type = validation.plate_type or ""
        plate_type_label = validation.plate_type_label or "Стандартный"

        event = PassageEvent(
            plate=plate,
            confidence=round(confidence, 1),
            score=round(score, 2),
            image_path=img_path,
            plate_image_path=plate_path,
            access_status=decision.status,
            access_reason=decision.reason,
            direction=direction,
            processing_time=round(processing_time, 3),
            plate_type=plate_type,
        )

        passage_id = 0
        try:
            passage_id = self.db.add_passage_with_id(
                plate=event.plate,
                access_status=event.access_status,
                access_reason=event.access_reason,
                confidence=event.confidence,
                score=event.score,
                image_path=event.image_path,
                plate_image_path=event.plate_image_path,
                direction=event.direction,
                processing_time=event.processing_time,
                timestamp=event.timestamp,
                plate_type=event.plate_type,
            )
        except Exception as e:
            logger.error(f"Ошибка записи события в SQLite: {e}")

        gate_state = self.gate.get_state()
        if decision.is_allowed:
            gate_state = self.gate.trigger_auto_open(plate, decision.reason)
            if getattr(config, "PARKING_MODE_ENABLED", True):
                try:
                    self.db.record_parking_movement(
                        plate, direction=direction, passage_id=passage_id, timestamp=event.timestamp
                    )
                except Exception as e:
                    logger.error(f"Ошибка учёта времени пребывания: {e}")

        display_plate = self.normalizer.format_display(plate, plate_type)
        with self._state_lock:
            self._cooldown_cache[plate] = time.time()
            self.latest_result = {
                "passage_id": passage_id,
                "plate": plate,
                "display_plate": display_plate,
                "plate_type": plate_type,
                "plate_type_label": plate_type_label,
                "access_status": decision.status,
                "access_reason": decision.reason,
                "confidence": round(confidence, 1),
                "score": round(score, 2),
                "direction": direction,
                "has_plate_photo": bool(plate_path),
                "has_full_photo": bool(img_path),
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            }
            self.system_state["access"] = decision.is_allowed
            self.system_state["passage_confirmed"] = True
            self.system_state["direction"] = direction
            self.system_state["status"] = "PASSAGE_CONFIRMED"
            self.system_state["gate"] = gate_state

        region = self.validator.get_region_name(plate) or "?"
        logger.info(
            f"ПРОЕЗД ПОДТВЕРЖДЁН: {display_plate} ({region}) | "
            f"{decision.status} — {decision.reason} | "
            f"conf={confidence:.1f}%, score={score:.1f}, dir={direction}"
        )

    def _record_uncertain(self, frame, plate_crop, tid: int, vehicle,
                          best_hyp: dict | None, processing_time: float) -> None:
        """Фиксирует неуверенное распознавание без предоставления доступа (Блок 37)."""
        plate_text = best_hyp["plate"] if best_hyp else "UNKNOWN"
        score = best_hyp["score"] if best_hyp else 0.0
        conf = best_hyp["avg_confidence"] if best_hyp else 0.0

        vehicle.event_created = True
        self.stabilizer.reset_track(tid)

        img_path, plate_path = self._save_photos(frame, plate_crop, f"UNCERTAIN_{plate_text}")
        reason = (
            f"Недостаточная уверенность распознавания "
            f"(score={score:.1f}, порог={config.MIN_SCORE:.1f})"
        )
        try:
            self.db.add_passage(
                plate=plate_text,
                access_status=AccessDecision.RECOGNITION_UNCERTAIN,
                access_reason=reason,
                confidence=round(conf, 1),
                score=round(score, 2),
                image_path=img_path,
                plate_image_path=plate_path,
                direction="UNKNOWN",
                processing_time=round(processing_time, 3),
            )
        except Exception as e:
            logger.error(f"Ошибка записи UNCERTAIN в SQLite: {e}")

        self.system_state["status"] = "RECOGNITION_UNCERTAIN"
        self.system_state["access"] = False
        logger.warning(f"Неуверенное распознавание (трек {tid}): {plate_text} — {reason}")

    def _handle_completed_tracks(self) -> None:
        completed = self.tracker.get_completed_tracks()
        if not completed:
            return
        for tid in list(completed.keys()):
            self.stabilizer.reset_track(tid)
            self._empty_ocr_streak.pop(tid, None)
            self._ocr_backoff_until.pop(tid, None)
        self.tracker.clear_completed()

    def _is_duplicate(self, plate: str) -> bool:
        last = self._cooldown_cache.get(plate)
        return last is not None and (time.time() - last) < config.DUPLICATE_COOLDOWN_SEC

    def _save_photos(self, frame, plate_img, plate: str):
        try:
            now = datetime.now()
            date_dir = now.strftime("%Y-%m-%d")
            time_str = now.strftime("%H-%M-%S")
            save_dir = os.path.join(config.IMAGES_DIR, date_dir)
            os.makedirs(save_dir, exist_ok=True)
            safe_plate = "".join(c for c in plate if c.isalnum() or c == "_") or "UNKNOWN"
            full_path = os.path.join(save_dir, f"{time_str}_{safe_plate}_full.jpg")
            plate_path = os.path.join(save_dir, f"{time_str}_{safe_plate}_plate.jpg")
            cv2.imwrite(full_path, frame)
            if plate_img is not None and plate_img.size > 0:
                cv2.imwrite(plate_path, plate_img)
            else:
                plate_path = None
            return full_path, plate_path
        except Exception as e:
            logger.error(f"Ошибка сохранения фото: {e}")
            return None, None

    def run(self):
        source_info = self.capture.get_source_info()
        logger.info(f"Запуск системы. Режим: {source_info['mode']}, источник: {source_info['source']}")
        self.running = True

        try:
            with self.capture as cap:
                is_file = cap.is_file_source()
                logger.info(f"Видеопоток открыт: {cap.get_frame_size()} @ {cap.get_fps():.1f} FPS")

                if not is_file:
                    self._worker_thread = threading.Thread(
                        target=self._ocr_worker_loop, daemon=True
                    )
                    self._worker_thread.start()

                while self.running:
                    try:
                        frame = cap.read()
                    except Exception as e:
                        logger.error(f"Ошибка чтения кадра: {e}")
                        time.sleep(0.3)
                        continue

                    if frame is None:
                        if is_file:
                            logger.info(f"Видеофайл завершён ({self.frame_count} кадров)")
                            break
                        time.sleep(0.15)
                        continue

                    self.frame_count += 1
                    self._skip_counter += 1
                    if self._skip_counter >= self._frame_skip:
                        self._skip_counter = 0
                        if is_file:
                            self.process_frame(frame)
                        else:
                            # Неблокирующий режим для USB-камеры: видео не тормозит во время OCR
                            _, active_tracks = self._prepare_detection_step(frame)
                            if active_tracks and self._ocr_queue.empty():
                                now_ts = time.time()
                                for tid, vehicle in active_tracks[:2]:
                                    if vehicle.event_created or now_ts < self._ocr_backoff_until.get(tid, 0.0):
                                        continue
                                    crop = self.detector.extract_plate_region(frame, vehicle.bbox)
                                    if crop is not None and crop.size > 0:
                                        try:
                                            self._ocr_queue.put_nowait(
                                                (frame.copy(), self.frame_count, tid, vehicle, crop)
                                            )
                                        except queue.Full:
                                            pass
                                        break
                            with self._state_lock:
                                self._handle_completed_tracks()
                                self.stabilizer.cleanup_expired()

                    with self._state_lock:
                        state_snapshot = dict(self.system_state)
                    display = self.debug.draw(frame, state_snapshot)
                    self.latest_frame = display

                    if not self.headless:
                        cv2.imshow("Vehicle Access System", display)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('q'):
                            break
                        elif key == ord('d'):
                            self.debug.toggle()
                        elif cv2.getWindowProperty("Vehicle Access System", cv2.WND_PROP_VISIBLE) < 1:
                            break
                    elif is_file:
                        time.sleep(0.01)

        except Exception as e:
            logger.critical(f"Критическая ошибка цикла обработки: {e}", exc_info=True)
        finally:
            self.stop()

    def stop(self):
        self.running = False
        try:
            self.capture.release()
        except Exception:
            pass
        try:
            self.ocr_engine.close()
        except Exception:
            pass
        if not self.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        logger.info(f"Система остановлена. Обработано кадров: {self.frame_count}")


if __name__ == "__main__":
    from web.app import create_app, app as flask_app
    import config as cfg

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    source = args[0] if args else None
    debug = "--debug" in sys.argv
    headless = "--headless" in sys.argv
    system = VehicleAccessSystem(video_source=source, debug=debug, headless=headless)

    create_app(system)
    flask_thread = threading.Thread(
        target=lambda: flask_app.run(host=cfg.WEB_HOST, port=cfg.WEB_PORT, debug=False, use_reloader=False),
        daemon=True,
    )
    flask_thread.start()
    logger.info(f"Локальный веб-интерфейс: http://{cfg.WEB_HOST}:{cfg.WEB_PORT}")

    try:
        system.run()
    except KeyboardInterrupt:
        system.stop()
    except Exception as e:
        logger.critical(f"Фатальная ошибка: {e}")
        system.stop()
