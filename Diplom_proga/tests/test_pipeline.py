"""
Расширенные тесты конвейера:
  - Все типы белорусских номеров (легковые, электромобили, грузовые/автобусы, прицепы, такси)
  - Детекция и OCR в сложных условиях (зелёные номера ЭМ, жёлтое такси, ночь, туман, 2-строчный)
  - Временная стабильность V и качество Q
  - Ручная корректировка проездов с обязательным аудитом
  - Все маршруты локального веб-интерфейса
"""

import os
import sys
import time
import unittest
from datetime import datetime
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
from access.access_controller import AccessController, AccessDecision
from access.auth import cleanup_old_logs, validate_operator_fio, verify_admin_credentials
from database.database import Database
from detection.plate_detector import PlateDetector
from filtering.normalizer import PlateNormalizer
from filtering.scorer import HypothesisScorer
from filtering.stabilizer import PlateStabilizer
from filtering.validator import PlateValidator
from ocr.tesseract_engine import OCRResult, TesseractEngine
from preprocessing.image_processor import ImageProcessor
from web.app import app as flask_app


def _make_plate_scene(text_lines, bg_color=(240, 240, 240), text_color=(15, 15, 15),
                      dark_factor=1.0, fog_blend=0.0, size=(640, 360), two_line=False):
    """Генерирует синтетический кадр с номерной пластиной для тестирования CV/OCR."""
    w_img, h_img = size
    frame = np.full((h_img, w_img, 3), 45, dtype=np.uint8)
    pw, ph = (170, 105) if two_line else (270, 60)
    px, py = (w_img - pw) // 2, (h_img - ph) // 2
    cv2.rectangle(frame, (px - 4, py - 4), (px + pw + 4, py + ph + 4), (20, 20, 20), -1)
    cv2.rectangle(frame, (px, py), (px + pw, py + ph), bg_color, -1)

    if two_line and len(text_lines) == 2:
        cv2.putText(frame, text_lines[0], (px + 18, py + 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.15, text_color, 3, cv2.LINE_AA)
        cv2.putText(frame, text_lines[1], (px + 14, py + 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.05, text_color, 3, cv2.LINE_AA)
    else:
        cv2.putText(frame, text_lines[0], (px + 14, py + 43),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.15, text_color, 3, cv2.LINE_AA)

    if dark_factor < 1.0:
        frame = np.clip(frame.astype(np.float32) * dark_factor, 0, 255).astype(np.uint8)
    if fog_blend > 0.0:
        fog = np.full_like(frame, 185)
        frame = cv2.addWeighted(frame, 1.0 - fog_blend, fog, fog_blend, 0)
    return frame


class TestAllBelarusianPlateFormats(unittest.TestCase):
    """Тесты нормализации и валидации всех категорий ТС (СТБ 914-99)."""

    def setUp(self):
        self.n = PlateNormalizer()
        self.v = PlateValidator()

    def test_passenger_plate(self):
        clean = self.n.full_normalize("1234 AB-7")
        res = self.v.validate(clean)
        self.assertTrue(res.is_valid)
        self.assertEqual(clean, "1234АВ7")
        self.assertEqual(res.plate_type, "PASSENGER")

    def test_ev_plate(self):
        clean = self.n.full_normalize("E 123 AB-7")
        res = self.v.validate(clean)
        self.assertTrue(res.is_valid, msg=res.errors)
        self.assertEqual(clean, "Е123АВ7")
        self.assertEqual(res.plate_type, "EV")
        self.assertEqual(self.n.format_display(clean), "Е123 АВ-7")

    def test_truck_bus_plate(self):
        clean = self.n.full_normalize("AB 1234-7")
        res = self.v.validate(clean)
        self.assertTrue(res.is_valid, msg=res.errors)
        self.assertEqual(clean, "АВ12347")
        self.assertEqual(res.plate_type, "TRUCK_BUS")
        self.assertEqual(self.n.format_display(clean), "АВ 1234-7")

    def test_truck_bus_ocr_digit_confusion(self):
        # 'B' на 2-й позиции спутана OCR с '8'
        clean = self.n.full_normalize("A812345")
        self.assertEqual(clean, "АВ12345")
        self.assertEqual(self.v.get_plate_type(clean), "TRUCK_BUS")

    def test_trailer_plate(self):
        clean = self.n.full_normalize("A 1234 B-5")
        res = self.v.validate(clean)
        self.assertTrue(res.is_valid, msg=res.errors)
        self.assertEqual(clean, "А1234В5")
        self.assertEqual(res.plate_type, "TRAILER")
        self.assertEqual(self.n.format_display(clean), "А 1234 В-5")

    def test_taxi_plate(self):
        clean = self.n.full_normalize("7 TAX 1234")
        res = self.v.validate(clean)
        self.assertTrue(res.is_valid, msg=res.errors)
        self.assertEqual(clean, "7ТАХ1234")
        self.assertEqual(res.plate_type, "TAXI")
        self.assertEqual(self.v.get_region_name(clean), "Минск")
        self.assertEqual(self.n.format_display(clean), "7 ТАХ 1234")


class TestWeatherAndSpecialPlatesCV(unittest.TestCase):
    """Проверка детектора, предобработки и OCR на электромобилях, грузовиках, такси и плохом освещении."""

    def setUp(self):
        self.det = PlateDetector()
        self.ocr = TesseractEngine()
        self.n = PlateNormalizer()
        self.v = PlateValidator()

    def _recognize_scene(self, frame):
        boxes = self.det.detect(frame)
        self.assertGreater(len(boxes), 0, "Детектор должен найти пластину номера")
        found = []
        for box in boxes[:2]:
            crop = self.det.extract_plate_region(frame, box, trim_by=False)
            for r in self.ocr.recognize(crop):
                clean = self.n.full_normalize(r.text)
                if self.v.is_valid_format(clean):
                    found.append(clean)
        return found

    def test_ev_green_characters_plate(self):
        # Зелёный шрифт на белом фоне (электромобиль)
        frame = _make_plate_scene(["E123AB-7"], bg_color=(245, 245, 245), text_color=(30, 150, 30))
        found = self._recognize_scene(frame)
        self.assertIn("Е123АВ7", found)

    def test_truck_bus_plate_cv(self):
        frame = _make_plate_scene(["AB 1234-7"])
        found = self._recognize_scene(frame)
        self.assertIn("АВ12347", found)

    def test_yellow_taxi_plate_cv(self):
        frame = _make_plate_scene(["7 TAX 1234"], bg_color=(40, 215, 245), text_color=(15, 15, 15))
        found = self._recognize_scene(frame)
        self.assertIn("7ТАХ1234", found)

    def test_low_light_night_plate_cv(self):
        frame = _make_plate_scene(["1234 AB-7"], dark_factor=0.35)
        self.assertEqual(ImageProcessor.analyze_lighting(frame), "LOW_LIGHT")
        found = self._recognize_scene(frame)
        self.assertIn("1234АВ7", found)

    def test_fog_low_contrast_plate_cv(self):
        frame = _make_plate_scene(["5678 EK-5"], fog_blend=0.60)
        found = self._recognize_scene(frame)
        self.assertIn("5678ЕК5", found)

    def test_two_line_truck_plate_cv(self):
        frame = _make_plate_scene(["AB", "1234-7"], two_line=True)
        found = self._recognize_scene(frame)
        self.assertIn("АВ12347", found)


class TestTemporalStabilityAndQuality(unittest.TestCase):
    """Проверка реального учёта V (временной стабильности) и Q (качества изображения)."""

    def test_scorer_uses_temporal_stability_and_quality(self):
        scorer = HypothesisScorer()
        t0 = time.time()
        instant_low_q = [
            OCRResult(text="1234АВ7", confidence=80.0, image_quality=30.0, timestamp=t0),
            OCRResult(text="1234АВ7", confidence=80.0, image_quality=30.0, timestamp=t0),
            OCRResult(text="1234АВ7", confidence=80.0, image_quality=30.0, timestamp=t0),
        ]
        spread_high_q = [
            OCRResult(text="1234АВ7", confidence=80.0, image_quality=90.0, timestamp=t0),
            OCRResult(text="1234АВ7", confidence=80.0, image_quality=90.0, timestamp=t0 + 1.0),
            OCRResult(text="1234АВ7", confidence=80.0, image_quality=90.0, timestamp=t0 + 2.0),
        ]
        d_low = scorer.score_group_detailed(instant_low_q, window_sec=2.0)
        d_high = scorer.score_group_detailed(spread_high_q, window_sec=2.0)
        self.assertGreater(d_high["score"], d_low["score"])
        self.assertGreater(d_high["time_span"], 1.5)
        self.assertAlmostEqual(d_high["avg_confidence"], 80.0, places=1)

    def test_stabilizer_groups_similar_and_requires_min_count(self):
        stab = PlateStabilizer()
        stab.window_sec = 5.0
        stab.min_count = 3
        stab.min_score = 50.0

        stab.add_observation(1, "1234АВ7", confidence=90, quality=85, strategy="otsu")
        plate, _, _ = stab.is_stable(1)
        self.assertIsNone(plate)

        stab.add_observation(1, "1234А87", confidence=70, quality=75, strategy="adaptive")
        stab.add_observation(1, "1234АВ7", confidence=92, quality=88, strategy="sharpen")
        plate, score, _ = stab.is_stable(1)
        self.assertEqual(plate, "1234АВ7")
        self.assertGreaterEqual(score, 50.0)
        details = stab.get_last_details(1)
        self.assertEqual(details["group_count"], 3)
        self.assertGreater(details["avg_confidence"], 85.0)


class TestDatabaseAuditAndManualEdit(unittest.TestCase):
    """Проверка фильтрации по датам, переименования ТС, ручной правки и аудита."""

    def test_date_to_inclusive_same_day(self):
        db = Database(":memory:")
        db.add_passage("1234АВ7", "ALLOWED", "Тест")
        today = datetime.now().strftime("%Y-%m-%d")
        rows = db.get_passages(date_from=today, date_to=today)
        self.assertEqual(len(rows), 1)
        self.assertEqual(db.get_passage_count(date_from=today, date_to=today), 1)

    def test_update_vehicle_rename_plate(self):
        db = Database(":memory:")
        db.add_vehicle("1234АВ7", "Старое авто", 1)
        ok = db.update_vehicle("1234АВ7", new_plate="5678ЕС7", description="Новое авто")
        self.assertTrue(ok)
        self.assertIsNone(db.get_vehicle("1234АВ7"))
        v = db.get_vehicle("5678ЕС7")
        self.assertIsNotNone(v)
        self.assertEqual(v["description"], "Новое авто")

    def test_manual_passage_edit_creates_audit_trail(self):
        db = Database(":memory:")
        db.add_passage("1234А87", "DENIED", "Отсутствует", confidence=61.0, score=58.0)
        pid = db.get_passages()[0]["id"]

        entries = db.update_passage_manual(
            passage_id=pid,
            new_plate="1234АВ7",
            new_status="ALLOWED",
            new_reason="Автомобиль найден в списке разрешённых",
            new_direction="IN",
            new_plate_type="PASSENGER",
            comment="Оператор уточнил символ B по фото",
        )
        self.assertGreaterEqual(len(entries), 2)

        updated = db.get_passage_by_id(pid)
        self.assertEqual(updated["plate"], "1234АВ7")
        self.assertEqual(updated["original_plate"], "1234А87")
        self.assertEqual(updated["is_edited"], 1)
        self.assertEqual(updated["access_status"], "ALLOWED")

        audit = db.get_audit_logs(entity_type="passage", entity_id=str(pid))
        self.assertEqual(len(audit), len(entries))
        self.assertEqual(audit[0]["comment"], "Оператор уточнил символ B по фото")

    def test_valid_until_today_is_allowed(self):
        db = Database(":memory:")
        today = datetime.now().strftime("%Y-%m-%d")
        db.add_vehicle("1234АВ7", "Разовый пропуск", 1, valid_from=today, valid_until=today)
        ctrl = AccessController(db)
        decision = ctrl.check_access("1234АВ7")
        self.assertTrue(decision.is_allowed, msg=decision.reason)


class TestWebRoutesAndAuditUI(unittest.TestCase):
    """Проверка локальных маршрутов Flask включая ручное редактирование, аудит и настройки."""

    def setUp(self):
        import web.app as web_module
        self.orig_db = web_module.db
        self.test_db = Database(":memory:")
        web_module.db = self.test_db
        flask_app.config["TESTING"] = True
        self.client = flask_app.test_client()

    def tearDown(self):
        import web.app as web_module
        web_module.db = self.orig_db

    def test_add_normalizes_all_types_and_creates_audit(self):
        for raw, expected in [("1234 ab-7", "1234АВ7"), ("E 123 AB-7", "Е123АВ7"), ("AB 1234-7", "АВ12347")]:
            resp = self.client.post(
                "/vehicles/add",
                data={"plate": raw, "description": "Тест", "access_allowed": "1"},
                follow_redirects=True,
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIsNotNone(self.test_db.get_vehicle(expected))
        audit = self.test_db.get_audit_logs(entity_type="vehicle")
        self.assertEqual(len(audit), 3)

    def test_add_rejects_invalid_plate(self):
        resp = self.client.post(
            "/vehicles/add",
            data={"plate": "2000ЕТ!", "description": "Брак", "access_allowed": "1"},
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(self.test_db.get_vehicle("2000ЕТ!"))

    def test_manual_edit_route_requires_comment_and_recalculates(self):
        self.test_db.add_vehicle("Е123АВ7", "Электромобиль", 1)
        self.test_db.add_passage("Е123А87", "DENIED", "Нет в базе")
        pid = self.test_db.get_passages()[0]["id"]

        resp = self.client.post(
            f"/journal/edit/{pid}",
            data={"plate": "E123AB7", "recalc_access": "1", "direction": "IN",
                  "comment": "Зелёный номер электромобиля уточнён по фото"},
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        updated = self.test_db.get_passage_by_id(pid)
        self.assertEqual(updated["plate"], "Е123АВ7")
        self.assertEqual(updated["access_status"], "ALLOWED")

        # Без авторизации администратора /audit перенаправляет на вход
        unauth_resp = self.client.get("/audit")
        self.assertEqual(unauth_resp.status_code, 302)
        self.assertIn("/admin/login", unauth_resp.headers.get("Location", ""))

        # После входа администратора /audit открывается и показывает запись
        login_resp = self.client.post(
            "/admin/login",
            data={"username": config.ADMIN_USERNAME, "password": "admin123"},
            follow_redirects=True,
        )
        self.assertEqual(login_resp.status_code, 200)
        audit_resp = self.client.get("/audit")
        self.assertEqual(audit_resp.status_code, 200)
        self.assertIn("Е123АВ7", audit_resp.data.decode("utf-8"))

    def test_duplicate_plate_and_temporary_vehicle_routes(self):
        r1 = self.client.post(
            "/vehicles/add",
            data={
                "plate": "1234 ab-7",
                "description": "Постоянный пропуск",
                "access_type": config.ACCESS_TYPE_PERMANENT,
                "access_allowed": "1",
            },
            follow_redirects=True,
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(len(self.test_db.get_all_vehicles()), 1)

        # Повторное добавление того же номера в другой раскладке отклоняется
        r_dup = self.client.post(
            "/vehicles/add",
            data={
                "plate": "1234АВ7",
                "description": "Дубликат",
                "access_type": config.ACCESS_TYPE_TEMPORARY,
                "access_allowed": "1",
            },
            follow_redirects=True,
        )
        self.assertEqual(r_dup.status_code, 200)
        self.assertEqual(len(self.test_db.get_all_vehicles()), 1)
        self.assertIn("уже существует", r_dup.data.decode("utf-8"))

    def test_operator_login_and_pending_decision_flow(self):
        import web.app as web_module
        orig_op = web_module._standalone_operator
        try:
            r_op = self.client.post(
                "/operator/login",
                data={"fio": "сидоров  пётр николаевич"},
                follow_redirects=True,
            )
            self.assertEqual(r_op.status_code, 200)
            self.assertEqual(web_module._get_active_operator(), "Сидоров Пётр Николаевич")

            self.test_db.add_passage(
                "Е123АВ7", "PENDING_OPERATOR", "Временный въезд",
                direction="UNKNOWN", plate_type="EV", operator_name="Сидоров Пётр Николаевич"
            )
            pid = self.test_db.get_passages()[0]["id"]

            r_allow = self.client.post(
                "/api/resolve_decision",
                json={"action": "allow_once", "plate": "E123AB7", "passage_id": pid},
            )
            self.assertEqual(r_allow.status_code, 200)
            payload = r_allow.get_json()
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["status"], "ALLOWED")
            self.assertEqual(payload["direction"], "IN")

            updated = self.test_db.get_passage_by_id(pid)
            self.assertEqual(updated["access_status"], "ALLOWED")
            self.assertEqual(updated["operator_name"], "Сидоров Пётр Николаевич")
            self.assertTrue(self.test_db.is_on_territory("Е123АВ7"))

            # Второй проезд того же номера (allow_permanent) закрывает въезд как ВЫЕЗД
            self.test_db.add_passage(
                "Е123АВ7", "PENDING_OPERATOR", "Второй проезд",
                direction="UNKNOWN", plate_type="EV", operator_name="Сидоров Пётр Николаевич"
            )
            pid2 = self.test_db.get_passages()[0]["id"]
            r_exit = self.client.post(
                "/api/resolve_decision",
                json={"action": "allow_permanent", "plate": "Е123АВ7", "passage_id": pid2},
            )
            self.assertEqual(r_exit.status_code, 200)
            self.assertEqual(r_exit.get_json()["direction"], "OUT")
            self.assertFalse(self.test_db.is_on_territory("Е123АВ7"))
            v = self.test_db.get_vehicle("Е123АВ7")
            self.assertIsNotNone(v)
            self.assertEqual(v["access_type"], config.ACCESS_TYPE_PERMANENT)
        finally:
            web_module._standalone_operator = orig_op

    def test_settings_and_export_csv(self):
        self.test_db.add_passage("1234АВ7", "ALLOWED", "В базе", confidence=91.5, score=84.2)
        resp_csv = self.client.get("/journal/export")
        self.assertEqual(resp_csv.status_code, 200)
        self.assertIn("1234АВ7", resp_csv.data.decode("utf-8-sig"))

        resp_settings = self.client.get("/settings")
        self.assertEqual(resp_settings.status_code, 200)
        self.assertIn("Метод 3", resp_settings.data.decode("utf-8"))

    def test_quick_allow_and_dashboard_state(self):
        resp_allow = self.client.post("/api/quick_allow", json={"plate": "E123AB7"})
        self.assertEqual(resp_allow.status_code, 200)
        self.assertTrue(resp_allow.get_json()["ok"])
        self.assertIsNotNone(self.test_db.get_vehicle("Е123АВ7"))

        dash = self.client.get("/api/dashboard_state")
        self.assertEqual(dash.status_code, 200)
        data = dash.get_json()
        self.assertIn("active_parking", data)
        self.assertIn("recent_passages", data)
        self.assertGreaterEqual(len(data["active_parking"]), 1)

    def test_gost_exports_word_pdf_excel_csv(self):
        import io
        import docx
        import openpyxl
        import pymupdf

        self.test_db.add_passage("1234АВ7", "ALLOWED", "В базе", confidence=92.0, score=86.5, plate_type="PASSENGER")
        self.test_db.add_passage("Е123АВ7", "DENIED", "Нет в базе", confidence=88.0, score=80.1, plate_type="EV")
        today = datetime.now().strftime("%Y-%m-%d")
        qs = f"date_from={today}&date_to={today}"

        # 1. Word (.docx)
        r_doc = self.client.get(f"/journal/export_word?{qs}")
        self.assertEqual(r_doc.status_code, 200)
        self.assertIn("wordprocessingml", r_doc.content_type)
        doc_obj = docx.Document(io.BytesIO(r_doc.data))
        full_text = "\n".join(p.text for p in doc_obj.paragraphs)
        self.assertIn("ЖУРНАЛ УЧЁТА ПРОЕЗДОВ", full_text)
        self.assertIn(today, full_text)
        table_text = "\n".join(c.text for row in doc_obj.tables[0].rows for c in row.cells)
        self.assertIn("1234АВ7", table_text)
        self.assertIn("Е123АВ7", table_text)

        # 2. PDF (.pdf)
        r_pdf = self.client.get(f"/journal/export_pdf?{qs}")
        self.assertEqual(r_pdf.status_code, 200)
        self.assertEqual(r_pdf.content_type, "application/pdf")
        pdf_doc = pymupdf.open("pdf", r_pdf.data)
        self.assertGreaterEqual(len(pdf_doc), 1)
        pdf_text = pdf_doc[0].get_text().replace("\xa0", " ")
        self.assertIn("1234АВ7", pdf_text)
        self.assertIn("Страница 1 из", pdf_text)
        pdf_doc.close()

        # 3. Excel (.xlsx)
        r_xls = self.client.get(f"/journal/export_excel?{qs}")
        self.assertEqual(r_xls.status_code, 200)
        self.assertIn("spreadsheetml", r_xls.content_type)
        wb = openpyxl.load_workbook(io.BytesIO(r_xls.data))
        ws = wb.active
        self.assertEqual(ws["A1"].font.name, "Times New Roman")
        xls_values = [cell.value for row in ws.iter_rows() for cell in row if cell.value]
        self.assertIn("1234АВ7", xls_values)


class TestTerritoryAuthAndConsensus(unittest.TestCase):
    """Тесты учёта времени на территории, доступа (постоянный/временный), авторизации и консенсуса."""

    def test_territory_auto_in_out_toggle_without_fees(self):
        db = Database(":memory:")
        t0 = 1_700_000_000.0
        r_in = db.record_territory_movement("1234АВ7", direction="UNKNOWN", passage_id=1, timestamp=t0)
        self.assertEqual(r_in["action"], "ENTRY")
        self.assertEqual(r_in["direction"], "IN")
        self.assertEqual(len(db.get_active_parking_sessions()), 1)

        # Следующий проезд того же номера (даже в латинице) автоматически считается ВЫЕЗДОМ
        r_out = db.record_territory_movement(
            "1234 ab-7", direction="UNKNOWN", passage_id=2, timestamp=t0 + 75 * 60
        )
        self.assertEqual(r_out["action"], "EXIT")
        self.assertEqual(r_out["direction"], "OUT")
        self.assertEqual(r_out["duration_minutes"], 75.0)
        self.assertNotIn("fee_amount", r_out)
        self.assertEqual(len(db.get_active_parking_sessions()), 0)

    def test_duplicate_plate_prevention_across_variants(self):
        db = Database(":memory:")
        self.assertTrue(db.add_vehicle("1234АВ7", "Служебная", 1, access_type=config.ACCESS_TYPE_PERMANENT))
        self.assertFalse(db.add_vehicle("1234 ab-7", "Повтор", 1, access_type=config.ACCESS_TYPE_TEMPORARY))
        self.assertEqual(len(db.get_all_vehicles()), 1)

    def test_access_controller_permanent_vs_temporary(self):
        db = Database(":memory:")
        db.add_vehicle("1234АВ7", "Постоянный", 1, access_type=config.ACCESS_TYPE_PERMANENT)
        db.add_vehicle("Е123АВ7", "Временный гость", 1, access_type=config.ACCESS_TYPE_TEMPORARY)
        ctrl = AccessController(db)

        d_perm = ctrl.check_access("1234АВ7")
        self.assertEqual(d_perm.status, AccessDecision.ALLOWED)
        self.assertTrue(d_perm.is_allowed)
        self.assertFalse(d_perm.is_pending)

        d_temp = ctrl.check_access("Е123АВ7")
        self.assertEqual(d_temp.status, AccessDecision.PENDING_OPERATOR)
        self.assertFalse(d_temp.is_allowed)
        self.assertTrue(d_temp.is_pending)

        d_unk = ctrl.check_access("0001НЕ7")
        self.assertEqual(d_unk.status, AccessDecision.DENIED)
        self.assertFalse(d_unk.is_allowed)
        self.assertFalse(d_unk.is_pending)

    def test_validate_operator_fio_and_admin_auth(self):
        ok, norm, err = validate_operator_fio("  иванов   сергей  петрович ")
        self.assertTrue(ok, msg=err)
        self.assertEqual(norm, "Иванов Сергей Петрович")

        ok2, norm2, err2 = validate_operator_fio("петров-водкин кузьма сергеевич")
        self.assertTrue(ok2, msg=err2)
        self.assertEqual(norm2, "Петров-Водкин Кузьма Сергеевич")

        for bad in ("", "Иванов Сергей", "Иванов1 Сергей Петрович", "А Б В", "Иванов Сергей Петрович Лишнее"):
            ok_bad, _, _ = validate_operator_fio(bad)
            self.assertFalse(ok_bad, msg=f"Должно отклоняться: {bad!r}")

        self.assertTrue(verify_admin_credentials(config.ADMIN_USERNAME, "admin123"))
        self.assertFalse(verify_admin_credentials(config.ADMIN_USERNAME, "wrong"))
        self.assertFalse(verify_admin_credentials("other", "admin123"))

    def test_log_retention_cleanup(self):
        import tempfile
        from datetime import timedelta

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = os.path.join(tmpdir, "system.log")
            old_rotated = os.path.join(tmpdir, "system.log.2020-01-01")
            with open(old_rotated, "w", encoding="utf-8") as f:
                f.write("2020-01-01 10:00:00 [INFO] old rotated\n")

            old_date = (datetime.now() - timedelta(days=20)).strftime("%Y-%m-%d %H:%M:%S")
            today_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(f"{old_date} [INFO] old entry\n")
                f.write("continuation of old entry\n")
                f.write(f"{today_date} [INFO] fresh entry\n")

            removed = cleanup_old_logs(log_path, retention_days=14)
            self.assertGreaterEqual(removed, 2)
            self.assertFalse(os.path.exists(old_rotated))
            with open(log_path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertNotIn("old entry", content)
            self.assertIn("fresh entry", content)

    def test_stabilizer_blocks_tie_until_consensus(self):
        stab = PlateStabilizer()
        stab.window_sec = 5.0
        stab.min_count = 3
        stab.min_score = 50.0
        stab.min_consensus = 0.60

        # Ничья 2 vs 2 (консенсус 0.50 < 0.60) — не должно подтверждаться
        stab.add_observation(7, "0001НЕ6", confidence=70, quality=70, strategy="otsu", frame_id=1)
        stab.add_observation(7, "0001НЕ8", confidence=70, quality=70, strategy="adaptive", frame_id=1)
        stab.add_observation(7, "0001НЕ6", confidence=70, quality=70, strategy="otsu", frame_id=2)
        stab.add_observation(7, "0001НЕ8", confidence=70, quality=70, strategy="adaptive", frame_id=2)
        plate, _, _ = stab.is_stable(7)
        self.assertIsNone(plate)

        # Появляются 2 уверенных кадра 0001НЕ8 (консенсус 4/6 = 0.667 >= 0.60)
        stab.add_observation(7, "0001НЕ8", confidence=88, quality=85, strategy="otsu", frame_id=3)
        stab.add_observation(7, "0001НЕ8", confidence=90, quality=88, strategy="sharpen", frame_id=4)
        plate, _, _ = stab.is_stable(7)
        self.assertEqual(plate, "0001НЕ8")


if __name__ == "__main__":
    unittest.main()
