"""
Расширенные тесты конвейера, стабилизации, БД, доступа и веб-интерфейса.
"""

import os
import sys
import time
import unittest
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
from access.access_controller import AccessController, AccessDecision
from database.database import Database
from filtering.scorer import HypothesisScorer
from filtering.stabilizer import PlateStabilizer
from ocr.tesseract_engine import OCRResult
from web.app import app as flask_app


class TestTemporalStabilityAndQuality(unittest.TestCase):
    """Проверка реального учёта V (временной стабильности) и Q (качества изображения)."""

    def test_scorer_uses_temporal_stability_and_quality(self):
        scorer = HypothesisScorer()
        t0 = time.time()
        # Одинаковые частота и confidence, но разные time_span и quality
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

        # 1 наблюдение — недостаточно
        stab.add_observation(1, "1234АВ7", confidence=90, quality=85, strategy="otsu")
        plate, _, _ = stab.is_stable(1)
        self.assertIsNone(plate)

        # Похожие наблюдения объединяются в одну группу и выбирают лучшую гипотезу
        stab.add_observation(1, "1234А87", confidence=70, quality=75, strategy="adaptive")
        stab.add_observation(1, "1234АВ7", confidence=92, quality=88, strategy="sharpen")
        plate, score, count = stab.is_stable(1)
        self.assertEqual(plate, "1234АВ7")
        self.assertGreaterEqual(score, 50.0)
        details = stab.get_last_details(1)
        self.assertEqual(details["group_count"], 3)
        self.assertGreater(details["avg_confidence"], 85.0)


class TestDatabaseAndAccessFixes(unittest.TestCase):
    """Проверка фильтрации по датам, переименования ТС и инклюзивности valid_until."""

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

    def test_valid_until_today_is_allowed(self):
        db = Database(":memory:")
        today = datetime.now().strftime("%Y-%m-%d")
        db.add_vehicle("1234АВ7", "Разовый пропуск", 1, valid_from=today, valid_until=today)
        ctrl = AccessController(db)
        decision = ctrl.check_access("1234АВ7")
        self.assertTrue(decision.is_allowed, msg=decision.reason)


class TestWebRoutes(unittest.TestCase):
    """Проверка локальных маршрутов Flask без запуска сетевого сервера."""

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

    def test_add_normalizes_latin_and_spaces(self):
        resp = self.client.post(
            "/vehicles/add",
            data={"plate": "1234 ab-7", "description": "Тест", "access_allowed": "1"},
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        v = self.test_db.get_vehicle("1234АВ7")
        self.assertIsNotNone(v)

    def test_add_rejects_invalid_plate(self):
        resp = self.client.post(
            "/vehicles/add",
            data={"plate": "2000ЕТ!", "description": "Брак", "access_allowed": "1"},
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(self.test_db.get_vehicle("2000ЕТ!"))

    def test_export_csv_bom_and_headers(self):
        self.test_db.add_passage("1234АВ7", "ALLOWED", "В базе", confidence=91.5, score=84.2)
        resp = self.client.get("/journal/export")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/csv", resp.content_type)
        body = resp.data.decode("utf-8-sig")
        self.assertIn("1234АВ7", body)
        self.assertIn("ALLOWED", body)


if __name__ == "__main__":
    unittest.main()
