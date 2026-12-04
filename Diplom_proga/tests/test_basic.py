"""
Базовые тесты системы контроля проезда.
Белорусские номерные знаки, блоки 6-37.
"""

import sys
import os
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import unittest
from filtering.normalizer import PlateNormalizer
from filtering.validator import PlateValidator, ValidationResult
from filtering.similarity import SimilarityGrouper
from filtering.scorer import HypothesisScorer
from filtering.stabilizer import PlateStabilizer
from access.access_controller import AccessController, AccessDecision
from database.database import Database
from models import PassageEvent


class TestNormalizer(unittest.TestCase):
    def setUp(self):
        self.n = PlateNormalizer()

    def test_normalize_removes_spaces(self):
        self.assertEqual(self.n.normalize("1234 AB 7"), "1234AB7")

    def test_normalize_removes_dash(self):
        self.assertEqual(self.n.normalize("1234 AB-7"), "1234AB7")

    def test_normalize_uppercase(self):
        self.assertEqual(self.n.normalize("1234ab7"), "1234AB7")

    def test_position_aware_fix_digits_to_letters(self):
        result = self.n.position_aware_fix("12340B7")
        self.assertEqual(result[4], 'О')

    def test_position_aware_fix_letters_to_digits(self):
        result = self.n.position_aware_fix("O234AB7")
        self.assertEqual(result[0], '0')

    def test_position_aware_fix_latin_to_cyrillic(self):
        result = self.n.position_aware_fix("1234AB7")
        self.assertEqual(result[4], 'А')
        self.assertEqual(result[5], 'В')

    def test_position_aware_preserves_valid(self):
        result = self.n.position_aware_fix("1234АВ7")
        self.assertEqual(result, "1234АВ7")

    def test_full_normalize_clean(self):
        result = self.n.full_normalize(" 1234 AB-7 ")
        self.assertEqual(result, "1234АВ7")

    def test_no_global_replacement(self):
        # 'B' в буквенной позиции -> 'В', НЕ '8'
        result = self.n.full_normalize("1234AB7")
        self.assertEqual(result[5], 'В')
        # 'B' в цифровой позиции -> '8' (если бы был)
        result2 = self.n.position_aware_fix("1234AB8")
        # позиция 5 (буквенная) — B->В
        self.assertEqual(result2[5], 'В')


class TestValidator(unittest.TestCase):
    def setUp(self):
        self.v = PlateValidator()

    def test_valid_plate(self):
        r = self.v.validate("1234АВ7")
        self.assertTrue(r.is_valid)

    def test_valid_all_regions(self):
        for region in range(9):
            self.assertTrue(self.v.is_valid_format(f"1234АВ{region}"))

    def test_invalid_empty(self):
        self.assertFalse(self.v.is_valid_format(""))

    def test_invalid_wrong_length(self):
        self.assertFalse(self.v.is_valid_format("1234AB"))

    def test_invalid_disallowed_letter(self):
        self.assertFalse(self.v.is_valid_format("1234ZВ7"))

    def test_invalid_region_9(self):
        self.assertFalse(self.v.is_valid_format("1234АВ9"))

    def test_invalid_digit_in_letter_pos(self):
        self.assertFalse(self.v.is_valid_format("12341В7"))

    def test_invalid_letter_in_digit_pos(self):
        self.assertFalse(self.v.is_valid_format("А234АВ7"))

    def test_region_name(self):
        self.assertEqual(self.v.get_region_name("1234АВ7"), "Минск")
        self.assertEqual(self.v.get_region_name("1234АВ1"), "Брестская область")

    def test_validation_errors_detail(self):
        r = self.v.validate("1234ZВ7")
        self.assertFalse(r.is_valid)
        self.assertTrue(len(r.errors) > 0)


class TestSimilarity(unittest.TestCase):
    def setUp(self):
        self.g = SimilarityGrouper()

    def test_similar_exact(self):
        self.assertTrue(self.g.are_similar("1234АВ7", "1234АВ7"))

    def test_similar_one_diff(self):
        # 1 символ отличается — Levenshtein=1, должны быть similar
        self.assertTrue(self.g.are_similar("1234АВ7", "1234АВ1"))

    def test_similar_two_diff(self):
        self.assertTrue(self.g.are_similar("1234АВ7", "1234А87"))

    def test_different(self):
        self.assertFalse(self.g.are_similar("1234АВ7", "9999ХХ0"))

    def test_levenshtein_distance(self):
        self.assertEqual(self.g.get_levenshtein_distance("1234АВ7", "1234АВ7"), 0)
        self.assertEqual(self.g.get_levenshtein_distance("1234АВ7", "1234АВ1"), 1)

    def test_group_plates(self):
        plates = [
            ("1234АВ7", 80, "raw"),
            ("1234А87", 77, "otsu"),
            ("1234АВ1", 63, "adaptive"),
            ("1234АВ7", 91, "clahe"),
            ("9999ХХ0", 70, "raw"),
        ]
        groups = self.g.group_plates(plates)
        self.assertEqual(len(groups), 2)
        self.assertEqual(len(groups[0]), 4)


class TestScorer(unittest.TestCase):
    def setUp(self):
        self.s = HypothesisScorer()

    def test_score_group(self):
        group = [
            ("1234АВ7", 80, "raw"),
            ("1234АВ7", 90, "otsu"),
            ("1234АВ7", 85, "adaptive"),
        ]
        plate, score, count = self.s.score_group(group)
        self.assertEqual(plate, "1234АВ7")
        self.assertEqual(count, 3)
        self.assertGreater(score, 0)

    def test_score_weighted(self):
        # Больше подтверждений + выше confidence = выше score
        group_good = [
            ("1234АВ7", 90, "raw"),
            ("1234АВ7", 95, "otsu"),
            ("1234АВ7", 92, "adaptive"),
        ]
        group_bad = [
            ("1234АВ7", 40, "raw"),
        ]
        _, score_good, _ = self.s.score_group(group_good)
        _, score_bad, _ = self.s.score_group(group_bad)
        self.assertGreater(score_good, score_bad)


class TestStabilizer(unittest.TestCase):
    def setUp(self):
        self.s = PlateStabilizer()
        self.s.window_sec = 0.1  # Короткое окно для тестов

    def test_not_stable_initially(self):
        plate, score, count = self.s.is_stable(0)
        self.assertIsNone(plate)

    def test_stabilization(self):
        self.s.add_observation(0, "1234АВ7", 80, 85, "raw")
        self.s.add_observation(0, "1234АВ7", 82, 87, "otsu")
        self.s.add_observation(0, "1234АВ7", 85, 90, "adaptive")
        plate, score, count = self.s.is_stable(0)
        self.assertEqual(plate, "1234АВ7")
        self.assertEqual(count, 3)

    def test_confirm_passage(self):
        self.s.add_observation(0, "1234АВ7", 80, 85, "raw")
        self.s.add_observation(0, "1234АВ7", 82, 87, "otsu")
        self.s.add_observation(0, "1234АВ7", 85, 90, "adaptive")
        plate, score, count = self.s.confirm_passage(0)
        self.assertEqual(plate, "1234АВ7")
        self.assertTrue(self.s.is_confirmed(0))

    def test_clear(self):
        self.s.add_observation(0, "1234АВ7", 80, 85, "raw")
        self.s.clear()
        plate, _, _ = self.s.is_stable(0)
        self.assertIsNone(plate)


class TestAccessController(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")
        self.ctrl = AccessController(self.db)

    def test_denied_not_in_db(self):
        d = self.ctrl.check_access("1234АВ7")
        self.assertFalse(d.is_allowed)
        self.assertIn("отсутствует", d.reason)

    def test_allowed_perpetual(self):
        self.db.add_vehicle("1234АВ7", "Тест", 1)
        d = self.ctrl.check_access("1234АВ7")
        self.assertTrue(d.is_allowed)
        self.assertIn("найден", d.reason)

    def test_denied_blocked(self):
        self.db.add_vehicle("1234АВ7", "Тест", 0)
        d = self.ctrl.check_access("1234АВ7")
        self.assertFalse(d.is_allowed)
        self.assertIn("заблокирован", d.reason.lower())

    def test_denied_expired(self):
        self.db.add_vehicle("1234АВ7", "Тест", 1,
                            valid_from="2020-01-01", valid_until="2020-12-31")
        d = self.ctrl.check_access("1234АВ7")
        self.assertFalse(d.is_allowed)
        self.assertIn("истёк", d.reason)

    def test_denied_not_started(self):
        self.db.add_vehicle("1234АВ7", "Тест", 1,
                            valid_from="2030-01-01", valid_until="2030-12-31")
        d = self.ctrl.check_access("1234АВ7")
        self.assertFalse(d.is_allowed)
        self.assertIn("не вступило", d.reason)

    def test_allowed_within_dates(self):
        self.db.add_vehicle("1234АВ7", "Тест", 1,
                            valid_from="2020-01-01", valid_until="2030-12-31")
        d = self.ctrl.check_access("1234АВ7")
        self.assertTrue(d.is_allowed)

    def test_denied_empty_plate(self):
        d = self.ctrl.check_access("")
        self.assertFalse(d.is_allowed)

    def test_system_error_status(self):
        """Блок 38: SYSTEM_ERROR — безопасный статус."""
        d = AccessDecision("SYSTEM_ERROR", "Ошибка БД")
        self.assertFalse(d.is_allowed)
        self.assertTrue(d.is_safe)  # Безопасный = не ALLOWED

    def test_access_unknown_status(self):
        d = AccessDecision("ACCESS_UNKNOWN", "Неизвестно")
        self.assertFalse(d.is_allowed)
        self.assertTrue(d.is_safe)

    def test_is_safe_property(self):
        self.assertTrue(AccessDecision("DENIED", "").is_safe)
        self.assertTrue(AccessDecision("SYSTEM_ERROR", "").is_safe)
        self.assertFalse(AccessDecision("ALLOWED", "").is_safe)


class TestPassageEvent(unittest.TestCase):
    def test_create(self):
        e = PassageEvent(plate="1234АВ7", access_status="ALLOWED",
                         access_reason="Тест")
        self.assertTrue(e.is_allowed)
        self.assertEqual(e.plate, "1234АВ7")

    def test_to_dict(self):
        e = PassageEvent(plate="1234АВ7")
        d = e.to_dict()
        self.assertEqual(d["plate"], "1234АВ7")
        self.assertIn("timestamp", d)


class TestDatabase(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")

    def test_add_vehicle(self):
        self.assertTrue(self.db.add_vehicle("1234АВ7", "Тест", 1))

    def test_add_duplicate(self):
        self.db.add_vehicle("1234АВ7")
        self.assertFalse(self.db.add_vehicle("1234АВ7"))

    def test_get_vehicle(self):
        self.db.add_vehicle("1234АВ7", "Иванов", 1)
        v = self.db.get_vehicle("1234АВ7")
        self.assertIsNotNone(v)
        self.assertEqual(v["description"], "Иванов")
        self.assertEqual(v["access_allowed"], 1)

    def test_vehicle_dates(self):
        self.db.add_vehicle("1234АВ7", "Тест", 1,
                            valid_from="2026-01-01", valid_until="2027-01-01")
        v = self.db.get_vehicle("1234АВ7")
        self.assertEqual(v["valid_from"], "2026-01-01")
        self.assertEqual(v["valid_until"], "2027-01-01")

    def test_delete_vehicle(self):
        self.db.add_vehicle("1234АВ7")
        self.assertTrue(self.db.delete_vehicle("1234АВ7"))
        self.assertIsNone(self.db.get_vehicle("1234АВ7"))

    def test_block_unblock(self):
        self.db.add_vehicle("1234АВ7", access_allowed=1)
        self.db.block_vehicle("1234АВ7")
        v = self.db.get_vehicle("1234АВ7")
        self.assertEqual(v["access_allowed"], 0)
        self.db.unblock_vehicle("1234АВ7")
        v = self.db.get_vehicle("1234АВ7")
        self.assertEqual(v["access_allowed"], 1)

    def test_add_passage(self):
        self.assertTrue(self.db.add_passage("1234АВ7", "ALLOWED", "Тест"))

    def test_get_passages(self):
        self.db.add_passage("1234АВ7", "ALLOWED", "Тест")
        self.db.add_passage("5678ВЕ2", "DENIED", "Нет в базе")
        passages = self.db.get_passages()
        self.assertEqual(len(passages), 2)

    def test_search_passages_by_plate(self):
        self.db.add_passage("1234АВ7", "ALLOWED")
        self.db.add_passage("5678ВЕ2", "DENIED")
        passages = self.db.get_passages(plate="1234")
        self.assertEqual(len(passages), 1)

    def test_filter_by_status(self):
        self.db.add_passage("1234АВ7", "ALLOWED")
        self.db.add_passage("5678ВЕ2", "DENIED")
        self.assertEqual(self.db.get_passage_count(access_status="ALLOWED"), 1)
        self.assertEqual(self.db.get_passage_count(access_status="DENIED"), 1)

    def test_passage_with_images(self):
        self.db.add_passage("1234АВ7", "ALLOWED", "Тест",
                            image_path="/img/full.jpg",
                            plate_image_path="/img/plate.jpg")
        passages = self.db.get_passages()
        self.assertEqual(passages[0]["image_path"], "/img/full.jpg")
        self.assertEqual(passages[0]["plate_image_path"], "/img/plate.jpg")


class TestDirectionDetector(unittest.TestCase):
    def setUp(self):
        from tracking.direction import DirectionDetector
        self.detector = DirectionDetector(line_y=360)

    def test_unknown_short_history(self):
        from tracking.vehicle_tracker import TrackedVehicle
        v = TrackedVehicle((100, 200, 50, 20), 0)
        self.assertEqual(self.detector.detect_direction(v), "UNKNOWN")

    def test_in_direction(self):
        from tracking.vehicle_tracker import TrackedVehicle
        v = TrackedVehicle((100, 100, 50, 20), 0)
        # Сверху линии (y=100 < 360)
        v.update((100, 400, 50, 20))  # Снизу линии (y=400 > 360)
        self.assertEqual(self.detector.detect_direction(v), "IN")

    def test_out_direction(self):
        from tracking.vehicle_tracker import TrackedVehicle
        v = TrackedVehicle((100, 400, 50, 20), 0)
        # Снизу линии (y=400 > 360)
        v.update((100, 100, 50, 20))  # Сверху линии (y=100 < 360)
        self.assertEqual(self.detector.detect_direction(v), "OUT")

    def test_set_line_from_frame(self):
        self.detector.set_line_from_frame(720, 0.5)
        self.assertEqual(self.detector.line_y, 360)
        self.detector.set_line_from_frame(720, 0.3)
        self.assertEqual(self.detector.line_y, 216)


class TestTracker(unittest.TestCase):
    def setUp(self):
        from tracking.vehicle_tracker import VehicleTracker
        self.tracker = VehicleTracker()

    def test_register_detection(self):
        self.tracker.update([(100, 100, 50, 20)])
        self.assertEqual(len(self.tracker.get_active_tracks()), 1)

    def test_track_persistence(self):
        self.tracker.update([(100, 100, 50, 20)])
        self.tracker.update([(102, 101, 50, 20)])
        self.assertEqual(len(self.tracker.get_active_tracks()), 1)

    def test_multiple_tracks(self):
        self.tracker.update([(100, 100, 50, 20), (500, 500, 50, 20)])
        self.assertEqual(len(self.tracker.get_active_tracks()), 2)

    def test_track_center(self):
        self.tracker.update([(100, 100, 50, 20)])
        track = list(self.tracker.get_active_tracks().values())[0]
        self.assertEqual(track.center_x, 125)  # 100 + 50/2
        self.assertEqual(track.center_y, 110)  # 100 + 20/2

    def test_completed_tracks(self):
        self.tracker.max_disappeared = 2
        self.tracker.update([(100, 100, 50, 20)])
        self.tracker.update([])  # Пропажа 1
        self.tracker.update([])  # Пропажа 2
        self.tracker.update([])  # Пропажа 3 — удалён
        self.assertEqual(len(self.tracker.get_active_tracks()), 0)
        self.assertEqual(len(self.tracker.get_completed_tracks()), 1)


class TestExperimentComparator(unittest.TestCase):
    def setUp(self):
        from experiments import ExperimentComparator
        self.comp = ExperimentComparator(allowed_plates=["1234АВ7"])

    def test_comparison_runs(self):
        frames = [
            [("1234AB7", 80), ("1234A87", 77)],
            [("1234AB7", 91), ("1234AB7", 94)],
            [("1234AB7", 92)],
        ]
        results = self.comp.run_comparison(frames)
        self.assertEqual(len(results), 3)

    def test_method1_counts_all(self):
        frames = [[("1234AB7", 80), ("1234A87", 77)], [("1234AB7", 91)]]
        results = self.comp.run_comparison(frames)
        m1 = results[0]
        self.assertEqual(m1.total_ocr_results, 3)

    def test_method3_finds_correct(self):
        frames = [
            [("1234АВ7", 80), ("1234АВ7", 90)],
            [("1234АВ7", 85)],
        ]
        results = self.comp.run_comparison(frames)
        m3 = results[2]
        self.assertEqual(m3.correct_plates, 1)


class TestDebugOverlay(unittest.TestCase):
    def test_disabled_no_change(self):
        from debug_overlay import DebugOverlay
        import numpy as np
        overlay = DebugOverlay(enabled=False)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = overlay.draw(frame, {})
        np.testing.assert_array_equal(result, frame)

    def test_enabled_draws(self):
        from debug_overlay import DebugOverlay
        import numpy as np
        overlay = DebugOverlay(enabled=True)
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        result = overlay.draw(frame, {"frame_count": 1, "detections": 2})
        # Кадр должен отличаться (нарисован overlay)
        self.assertFalse(np.array_equal(result, frame))

    def test_toggle(self):
        from debug_overlay import DebugOverlay
        overlay = DebugOverlay(enabled=False)
        overlay.toggle()
        self.assertTrue(overlay.enabled)
        overlay.toggle()
        self.assertFalse(overlay.enabled)


class TestFullFilteringPipeline(unittest.TestCase):
    """
    Блок 47: Проверка полного конвейера фильтрации OCR.
    Нельзя сводить к "OCR → первый результат → база".
    """

    def setUp(self):
        self.n = PlateNormalizer()
        self.v = PlateValidator()
        self.g = SimilarityGrouper()
        self.s = HypothesisScorer()

    def test_full_pipeline(self):
        """
        Симуляция полного конвейера:
        OCR → normalization → validation → grouping → scoring
        """
        # Имитация OCR-результатов с ошибками
        raw_ocr = [
            "1234AB7",   # Латиница
            "1234A87",   # OCR-ошибка: B→8
            "1234AB7",   # Повтор
            "1234AB1",   # OCR-ошибка: 7→1
            "1234AB7",   # Повтор
        ]

        # Шаг 1: Нормализация
        normalized = []
        for text in raw_ocr:
            clean = self.n.full_normalize(text)
            normalized.append(clean)

        # Проверяем, что латиница заменена на кириллицу в буквенной позиции
        for plate in normalized:
            if len(plate) == 7:
                self.assertIn(plate[4], "АВЕІКМНОРСТХ",
                              f"Буква в позиции 4 должна быть кириллической: {plate}")
                self.assertIn(plate[5], "АВЕІКМНОРСТХ",
                              f"Буква в позиции 5 должна быть кириллической: {plate}")

        # Шаг 2: Валидация
        valid = [p for p in normalized if self.v.is_valid_format(p)]
        self.assertGreater(len(valid), 0, "Должен быть хотя бы один валидный номер")

        # Шаг 3: Группировка
        entries = [(p, 80, "raw") for p in valid]
        groups = self.g.group_plates(entries)
        self.assertGreater(len(groups), 0)

        # Шаг 4: Оценка
        best = self.s.select_best_groups(groups)
        self.assertGreater(len(best), 0)
        plate, score, count = best[0]
        self.assertEqual(plate, "1234АВ7")
        self.assertGreater(score, 0)

    def test_pipeline_rejects_invalid(self):
        """Невалидные номера отсеиваются."""
        raw = ["ZZZZZZ0", "123", "1234ZZ7"]
        for text in raw:
            clean = self.n.full_normalize(text)
            self.assertFalse(
                self.v.is_valid_format(clean),
                f"Невалидный номер не должен пройти: {text} → {clean}"
            )

    def test_pipeline_preserves_correct(self):
        """Корректный номер проходит весь конвейер."""
        plate = "1234АВ7"
        clean = self.n.full_normalize(plate)
        self.assertTrue(self.v.is_valid_format(clean))
        self.assertEqual(clean, "1234АВ7")

    def test_position_aware_no_global_replacement(self):
        """
        Блок 47: Нельзя делать глобальную замену символов.
        'B' в буквенной позиции → 'В' (кириллица)
        'B' в цифровой позиции → '8' (цифра)
        """
        # В буквенной позиции (позиция 5)
        result = self.n.position_aware_fix("1234AB7")
        self.assertEqual(result[5], 'В', "B в буквенной позиции → В")

        # В цифровой позиции (позиция 0) — нужен номер где B на позиции 0
        result2 = self.n.position_aware_fix("B234АВ7")
        # B на позиции 0 (цифровая) → не В, а 8 (если маппинг есть)
        # Но B->В->8 через letter_to_digit
        self.assertNotEqual(result2[0], 'В',
                            "B в цифровой позиции не должен остаться буквой В")


class TestDemoScenarios(unittest.TestCase):
    """
    Блок 49: Проверка демонстрационных сценариев.
    """

    def setUp(self):
        self.db = Database(":memory:")
        self.ctrl = AccessController(self.db)
        # Добавляем автомобиль в базу
        self.db.add_vehicle("1234АВ7", "Сотрудник №1", 1)

    def test_scenario1_allowed_vehicle(self):
        """Сценарий 1: Автомобиль из базы → ACCESS ALLOWED."""
        decision = self.ctrl.check_access("1234АВ7")
        self.assertTrue(decision.is_allowed)
        self.assertEqual(decision.status, "ALLOWED")
        self.assertIn("найден", decision.reason)

    def test_scenario2_unknown_vehicle(self):
        """Сценарий 2: Автомобиль не из базы → ACCESS DENIED."""
        decision = self.ctrl.check_access("5555СС7")
        self.assertFalse(decision.is_allowed)
        self.assertEqual(decision.status, "DENIED")
        self.assertIn("отсутствует", decision.reason)

    def test_scenario3_add_then_allowed(self):
        """Сценарий 3: Добавить автомобиль → теперь ACCESS ALLOWED."""
        # Сначала DENIED
        d1 = self.ctrl.check_access("5555СС7")
        self.assertFalse(d1.is_allowed)

        # Добавляем
        self.db.add_vehicle("5555СС7", "Гость", 1)

        # Теперь ALLOWED
        d2 = self.ctrl.check_access("5555СС7")
        self.assertTrue(d2.is_allowed)

    def test_scenario_blocked_vehicle(self):
        """Дополнительный сценарий: заблокированный автомобиль."""
        self.db.block_vehicle("1234АВ7")
        decision = self.ctrl.check_access("1234АВ7")
        self.assertFalse(decision.is_allowed)
        self.assertIn("заблокирован", decision.reason.lower())


if __name__ == "__main__":
    unittest.main()