"""
Локальный веб-интерфейс системы контроля проезда (Блоки 5, 20, 25, 26, 27, 39, 40, 41).
Flask работает только локально на 127.0.0.1:5000.
"""

import time
import os
import logging
from flask import Flask, render_template, request, redirect, url_for, Response, jsonify, flash
import cv2
import config
from access.access_controller import AccessController
from database.database import Database
from experiments import ExperimentComparator
from filtering.normalizer import PlateNormalizer
from filtering.validator import PlateValidator
from web import exporters

logger = logging.getLogger(__name__)

_template_dir = os.path.join(config.RESOURCE_DIR, "web", "templates")
_static_dir = os.path.join(config.RESOURCE_DIR, "web", "static")
app = Flask(__name__, template_folder=_template_dir, static_folder=_static_dir)
app.secret_key = "local-vehicle-access-system-secret"
db = Database()
normalizer = PlateNormalizer()
validator = PlateValidator()


def _normalize_search_plate(text: str) -> str:
    """Нормализует поисковый запрос (пробелы/дефисы/латиница -> кириллица)."""
    cleaned = normalizer.normalize(text)
    return "".join(config.PLATE_LATIN_TO_CYRILLIC.get(ch, ch) for ch in cleaned)


def _audit(entity_type: str, entity_id: str, action: str,
           field_name: str = "", old_val: str = "", new_val: str = "", comment: str = "") -> None:
    """Записывает событие аудита в SQLite и в system.log."""
    try:
        db.add_audit_log(entity_type, entity_id, action, field_name, old_val, new_val, comment)
    except Exception as e:
        logger.error(f"Ошибка записи аудита в БД: {e}")
    logger.info(
        f"[AUDIT] {action} | {entity_type}#{entity_id} | {field_name}: '{old_val}' -> '{new_val}' | {comment}"
    )


def _extract_journal_filters() -> dict:
    """Извлекает единый набор фильтров журнала из query-параметров."""
    plate_raw = request.args.get("plate", "").strip()
    return {
        "plate_raw": plate_raw,
        "plate_query": _normalize_search_plate(plate_raw) if plate_raw else "",
        "date_from": request.args.get("date_from", "").strip(),
        "date_to": request.args.get("date_to", "").strip(),
        "status_filter": request.args.get("status", "").strip(),
        "direction_filter": request.args.get("direction", "").strip(),
        "only_edited": request.args.get("only_edited", "") == "1",
    }


def _query_filtered_passages(filters: dict, limit: int = 10000, offset: int = 0) -> list[dict]:
    return db.get_passages(
        plate=filters["plate_query"] or None,
        date_from=filters["date_from"] or None,
        date_to=filters["date_to"] or None,
        access_status=filters["status_filter"] or None,
        direction=filters["direction_filter"] or None,
        only_edited=filters["only_edited"],
        limit=limit,
        offset=offset,
    )


def generate_video_stream(system):
    """Генератор MJPEG для видеопотока в браузере."""
    while system.running:
        frame = system.latest_frame
        if frame is None:
            time.sleep(0.1)
            continue
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            time.sleep(0.05)
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        time.sleep(0.08)


@app.route("/")
def index():
    """Главная страница панели контроля проезда."""
    vehicles = db.get_all_vehicles()
    recent_passages = db.get_passages(limit=8)
    stats = db.get_today_stats()
    active_parking = db.get_active_parking_sessions(limit=15)
    closed_parking = db.get_closed_parking_sessions(limit=5)
    system = getattr(app, "_system", None)
    debug_enabled = bool(system.debug.enabled) if system else config.DEBUG_MODE
    return render_template(
        "index.html",
        vehicles=vehicles,
        passages=recent_passages,
        stats=stats,
        active_parking=active_parking,
        closed_parking=closed_parking,
        debug_enabled=debug_enabled,
        plate_type_labels=config.PLATE_TYPE_LABELS,
        parking_enabled=getattr(config, "PARKING_MODE_ENABLED", True),
    )


@app.route("/video_feed")
def video_feed():
    """Видеопоток MJPEG."""
    system = getattr(app, "_system", None)
    if system and system.running:
        return Response(
            generate_video_stream(system),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )
    return "Камера не активна", 200


@app.route("/api/toggle_debug", methods=["POST"])
def toggle_debug():
    """Переключает режим отладки на живом видеопотоке."""
    system = getattr(app, "_system", None)
    if system:
        system.debug.toggle()
        _audit("system", "debug", "TOGGLE_DEBUG", "debug_mode",
               str(not system.debug.enabled), str(system.debug.enabled),
               "Переключение режима отладки через веб-интерфейс")
        return jsonify({"enabled": system.debug.enabled})
    return jsonify({"enabled": False, "error": "Система видеоконтроля не запущена"})


@app.route("/api/quick_allow", methods=["POST"])
def quick_allow_plate():
    """Быстрое добавление распознанного номера в базу разрешённых ТС."""
    data = request.get_json(silent=True) or request.form
    raw_plate = (data.get("plate") or "").strip()
    plate = normalizer.full_normalize(raw_plate)
    validation = validator.validate(plate)
    if not validation.is_valid:
        return jsonify({"ok": False, "error": f"Некорректный номер: {raw_plate}"}), 400

    desc = (data.get("description") or "Добавлено оператором с главной панели").strip()
    added = db.add_vehicle(plate, desc, access_allowed=1)
    if not added:
        db.unblock_vehicle(plate)

    pid = db.add_passage_with_id(
        plate=plate,
        access_status="ALLOWED",
        access_reason="Добавлено в список разрешённых оператором",
        confidence=100.0,
        score=100.0,
        direction="IN",
        plate_type=validation.plate_type or "",
    )
    if getattr(config, "PARKING_MODE_ENABLED", True):
        db.record_parking_movement(plate, direction="IN", passage_id=pid)

    _audit("vehicle", plate, "QUICK_ALLOW", "access_allowed", "0", "1", desc)
    return jsonify({"ok": True, "plate": plate})


@app.route("/parking/checkout/<int:session_id>", methods=["POST"])
def parking_checkout(session_id):
    """Отметка выезда автомобиля с территории с расчётом времени и тарифа."""
    res = db.close_parking_session_manual(session_id)
    if res:
        _audit("parking", res["plate"], "CHECKOUT", "status", "ACTIVE", "CLOSED",
               f"Выезд: {res['duration_minutes']} мин, к оплате: {res['fee_amount']} BYN")
        flash(
            f"ТС {res['plate']}: время на территории {res['duration_minutes']} мин, "
            f"начислено {res['fee_amount']} BYN",
            "success",
        )
    else:
        flash("Активная сессия не найдена", "error")
    return redirect(url_for("index"))


@app.route("/api/dashboard_state")
def dashboard_state():
    """Единый быстрый JSON-снимок состояния системы для автообновления главной панели."""
    system = getattr(app, "_system", None)
    stats = db.get_today_stats()
    recent = db.get_passages(limit=8)
    active_parking = db.get_active_parking_sessions(limit=15)

    state = (system.system_state or {}) if system else {}
    latest = dict(system.latest_result) if (system and system.latest_result) else {
        "plate": "-",
        "display_plate": "—",
        "plate_type_label": "",
        "access_status": None,
        "access_reason": "Ожидание транспортного средства..." if system else "Система видеоконтроля не запущена",
        "confidence": None,
        "score": None,
        "direction": None,
        "passage_id": None,
        "has_plate_photo": False,
    }

    return jsonify({
        "latest": latest,
        "system_status": state.get("status", "IDLE" if system else "OFFLINE"),
        "lighting": state.get("lighting", "NORMAL"),
        "candidate_plate": state.get("candidate_plate"),
        "observations": state.get("observations", 0),
        "today_stats": stats,
        "recent_passages": recent,
        "active_parking": active_parking,
    })


@app.route("/latest_result")
def latest_result():
    """Совместимый JSON-эндпоинт последнего результата распознавания."""
    system = getattr(app, "_system", None)
    stats = db.get_today_stats()
    if system:
        state = system.system_state or {}
        if system.latest_result:
            payload = dict(system.latest_result)
            payload["system_status"] = state.get("status", "IDLE")
            payload["lighting"] = state.get("lighting", "NORMAL")
            payload["candidate_plate"] = state.get("candidate_plate")
            payload["observations"] = state.get("observations", 0)
            payload["today_stats"] = stats
            return jsonify(payload)
        return jsonify({
            "plate": "-",
            "display_plate": "—",
            "plate_type_label": "",
            "access_status": None,
            "access_reason": "Ожидание транспортного средства...",
            "confidence": None,
            "score": None,
            "direction": None,
            "system_status": state.get("status", "IDLE"),
            "lighting": state.get("lighting", "NORMAL"),
            "candidate_plate": state.get("candidate_plate"),
            "observations": state.get("observations", 0),
            "today_stats": stats,
        })
    return jsonify({
        "plate": "-",
        "display_plate": "—",
        "plate_type_label": "",
        "access_status": None,
        "access_reason": "Система видеоконтроля не запущена",
        "confidence": None,
        "score": None,
        "direction": None,
        "system_status": "OFFLINE",
        "lighting": "NORMAL",
        "today_stats": stats,
    })


# === Управление ТС (Блок 20) ===

@app.route("/vehicles")
def vehicles_list():
    q = request.args.get("q", "").strip()
    vehicles = db.get_all_vehicles()
    if q:
        q_norm = _normalize_search_plate(q)
        vehicles = [
            v for v in vehicles
            if q_norm in v["plate"] or q.lower() in (v.get("description") or "").lower()
        ]
    for v in vehicles:
        v["type_label"] = validator.get_plate_type_label(v["plate"]) or "Нестандартный"
    return render_template("vehicles.html", vehicles=vehicles, q=q)


@app.route("/vehicles/add", methods=["GET", "POST"])
def vehicle_add():
    if request.method == "POST":
        raw_plate = request.form.get("plate", "").strip()
        plate = normalizer.full_normalize(raw_plate)
        desc = request.form.get("description", "").strip()
        access_allowed = 1 if request.form.get("access_allowed") else 0
        valid_from = request.form.get("valid_from", "").strip() or None
        valid_until = request.form.get("valid_until", "").strip() or None

        if not plate:
            flash("Введите номер ТС", "error")
            return redirect(url_for("vehicle_add"))

        validation = validator.validate(plate)
        if not validation.is_valid:
            flash(f"Некорректный формат номера '{raw_plate}': {'; '.join(validation.errors)}", "error")
            return redirect(url_for("vehicle_add"))

        if db.add_vehicle(plate, desc, access_allowed, valid_from, valid_until):
            _audit("vehicle", plate, "CREATE", "plate", "", plate,
                   f"Добавлено ТС ({validation.plate_type_label}): {desc or 'без описания'}")
            flash(f"ТС {plate} ({validation.plate_type_label}) добавлено", "success")
        else:
            flash(f"ТС {plate} уже существует", "error")
        return redirect(url_for("vehicles_list"))
    return render_template("vehicle_form.html", vehicle=None, action="add")


@app.route("/vehicles/edit/<plate>", methods=["GET", "POST"])
def vehicle_edit(plate):
    vehicle = db.get_vehicle(plate)
    if not vehicle:
        flash("ТС не найдено", "error")
        return redirect(url_for("vehicles_list"))
    if request.method == "POST":
        raw_new_plate = request.form.get("plate", "").strip()
        new_plate = normalizer.full_normalize(raw_new_plate) if raw_new_plate else plate
        validation = validator.validate(new_plate)
        if not validation.is_valid:
            flash(f"Некорректный формат номера '{raw_new_plate}': {'; '.join(validation.errors)}", "error")
            return redirect(url_for("vehicle_edit", plate=plate))

        desc = request.form.get("description", "").strip()
        access_allowed = 1 if request.form.get("access_allowed") else 0
        valid_from = request.form.get("valid_from", "").strip() or None
        valid_until = request.form.get("valid_until", "").strip() or None

        ok = db.update_vehicle(
            plate,
            new_plate=new_plate,
            description=desc,
            access_allowed=access_allowed,
            valid_from=valid_from,
            valid_until=valid_until,
        )
        if ok:
            _audit("vehicle", new_plate, "UPDATE", "vehicle", plate,
                   f"{new_plate} (allowed={access_allowed})", f"Обновлено ТС: {desc}")
            flash(f"ТС {new_plate} обновлено", "success")
        else:
            flash(f"Не удалось обновить ТС (возможно, номер {new_plate} уже занят)", "error")
        return redirect(url_for("vehicles_list"))
    return render_template("vehicle_form.html", vehicle=vehicle, action="edit")


@app.route("/vehicles/delete/<plate>", methods=["POST"])
def vehicle_delete(plate):
    if db.delete_vehicle(plate):
        _audit("vehicle", plate, "DELETE", "plate", plate, "", "Удаление ТС из базы")
        flash(f"ТС {plate} удалено", "success")
    return redirect(url_for("vehicles_list"))


@app.route("/vehicles/block/<plate>", methods=["POST"])
def vehicle_block(plate):
    if db.block_vehicle(plate):
        _audit("vehicle", plate, "BLOCK", "access_allowed", "1", "0", "Временная блокировка ТС")
        flash(f"ТС {plate} заблокировано", "success")
    return redirect(url_for("vehicles_list"))


@app.route("/vehicles/unblock/<plate>", methods=["POST"])
def vehicle_unblock(plate):
    if db.unblock_vehicle(plate):
        _audit("vehicle", plate, "UNBLOCK", "access_allowed", "0", "1", "Разблокировка ТС")
        flash(f"ТС {plate} разблокировано", "success")
    return redirect(url_for("vehicles_list"))


# === Журнал проездов, ручная правка и выгрузки по ГОСТ ===

@app.route("/journal")
def journal():
    f = _extract_journal_filters()
    try:
        page = max(1, int(request.args.get("page", 1)))
    except ValueError:
        page = 1
    per_page = 20
    offset = (page - 1) * per_page

    passages = _query_filtered_passages(f, limit=per_page, offset=offset)
    total = db.get_passage_count(
        plate=f["plate_query"] or None,
        date_from=f["date_from"] or None,
        date_to=f["date_to"] or None,
        access_status=f["status_filter"] or None,
        direction=f["direction_filter"] or None,
        only_edited=f["only_edited"],
    )
    total_pages = max(1, (total + per_page - 1) // per_page)

    return render_template(
        "journal.html",
        passages=passages,
        page=page,
        total_pages=total_pages,
        total=total,
        plate=f["plate_raw"],
        date_from=f["date_from"],
        date_to=f["date_to"],
        status_filter=f["status_filter"],
        direction_filter=f["direction_filter"],
        only_edited=f["only_edited"],
        plate_type_labels=config.PLATE_TYPE_LABELS,
    )


@app.route("/journal/edit/<int:passage_id>", methods=["GET", "POST"])
def passage_edit(passage_id):
    """Ручное редактирование события проезда с обязательным логированием аудита."""
    passage = db.get_passage_by_id(passage_id)
    if not passage:
        flash("Событие проезда не найдено", "error")
        return redirect(url_for("journal"))

    if request.method == "POST":
        raw_plate = request.form.get("plate", "").strip()
        new_plate = normalizer.full_normalize(raw_plate)
        comment = request.form.get("comment", "").strip()
        recalc_access = request.form.get("recalc_access") == "1"
        direction = request.form.get("direction", "UNKNOWN").strip() or "UNKNOWN"

        if not comment:
            flash("Укажите причину ручной корректировки (обязательно для журнала аудита)", "error")
            return redirect(url_for("passage_edit", passage_id=passage_id))

        validation = validator.validate(new_plate)
        if not validation.is_valid:
            flash(f"Некорректный формат номера '{raw_plate}': {'; '.join(validation.errors)}", "error")
            return redirect(url_for("passage_edit", passage_id=passage_id))

        if recalc_access:
            ctrl = AccessController(db)
            decision = ctrl.check_access(new_plate)
            new_status = decision.status
            new_reason = decision.reason
        else:
            new_status = request.form.get("access_status", passage["access_status"]).strip()
            new_reason = request.form.get("access_reason", "").strip() or "Скорректировано оператором вручную"

        entries = db.update_passage_manual(
            passage_id=passage_id,
            new_plate=new_plate,
            new_status=new_status,
            new_reason=new_reason,
            new_direction=direction,
            new_plate_type=validation.plate_type or "",
            comment=comment,
        )
        for e in entries:
            logger.warning(
                f"[AUDIT] MANUAL_EDIT passage#{passage_id} | "
                f"{e['field_name']}: '{e['old_value']}' -> '{e['new_value']}' | Причина: {comment}"
            )
        flash(f"Запись #{passage_id} обновлена и зафиксирована в журнале аудита", "success")
        return redirect(url_for("passage_edit", passage_id=passage_id))

    history = db.get_audit_logs(entity_type="passage", entity_id=str(passage_id), limit=50)
    return render_template(
        "passage_edit.html",
        passage=passage,
        history=history,
        plate_type_labels=config.PLATE_TYPE_LABELS,
    )


@app.route("/journal/photo/<int:passage_id>")
def passage_photo(passage_id):
    row = db.get_passage_by_id(passage_id)
    if row and row.get("image_path") and os.path.exists(row["image_path"]):
        with open(row["image_path"], "rb") as f:
            return Response(f.read(), mimetype="image/jpeg")
    return "Фото не найдено", 404


@app.route("/journal/plate_photo/<int:passage_id>")
def passage_plate_photo(passage_id):
    row = db.get_passage_by_id(passage_id)
    if row and row.get("plate_image_path") and os.path.exists(row["plate_image_path"]):
        with open(row["plate_image_path"], "rb") as f:
            return Response(f.read(), mimetype="image/jpeg")
    return "Фото не найдено", 404


@app.route("/journal/export")
def journal_export():
    f = _extract_journal_filters()
    passages = _query_filtered_passages(f)
    data = exporters.export_csv(passages)
    filename = exporters.build_export_filename("csv", f["date_from"], f["date_to"])
    return Response(
        data,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.route("/journal/export_excel")
def journal_export_excel():
    f = _extract_journal_filters()
    passages = _query_filtered_passages(f)
    data = exporters.export_excel(
        passages, plate=f["plate_raw"], date_from=f["date_from"],
        date_to=f["date_to"], status=f["status_filter"],
        direction=f["direction_filter"], only_edited=f["only_edited"],
    )
    filename = exporters.build_export_filename("xlsx", f["date_from"], f["date_to"])
    return Response(
        data,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.route("/journal/export_word")
def journal_export_word():
    f = _extract_journal_filters()
    passages = _query_filtered_passages(f)
    data = exporters.export_word(
        passages, plate=f["plate_raw"], date_from=f["date_from"],
        date_to=f["date_to"], status=f["status_filter"],
        direction=f["direction_filter"], only_edited=f["only_edited"],
    )
    filename = exporters.build_export_filename("docx", f["date_from"], f["date_to"])
    return Response(
        data,
        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.route("/journal/export_pdf")
def journal_export_pdf():
    f = _extract_journal_filters()
    passages = _query_filtered_passages(f)
    data = exporters.export_pdf(
        passages, plate=f["plate_raw"], date_from=f["date_from"],
        date_to=f["date_to"], status=f["status_filter"],
        direction=f["direction_filter"], only_edited=f["only_edited"],
    )
    filename = exporters.build_export_filename("pdf", f["date_from"], f["date_to"])
    return Response(
        data,
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# === Аудит и системные логи ===

@app.route("/audit")
def audit_view():
    entity_type = request.args.get("entity_type", "").strip()
    logs = db.get_audit_logs(entity_type=entity_type or None, limit=150)

    system_log_lines: list[str] = []
    if os.path.exists(config.LOG_FILE):
        try:
            with open(config.LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
                system_log_lines = f.readlines()[-150:]
                system_log_lines.reverse()
        except Exception as e:
            system_log_lines = [f"Ошибка чтения лога: {e}"]

    return render_template(
        "audit.html",
        logs=logs,
        entity_type=entity_type,
        system_log_lines=system_log_lines,
    )


# === Настройки и экспериментальное сравнение ===

@app.route("/settings", methods=["GET", "POST"])
def settings_view():
    system = getattr(app, "_system", None)

    if request.method == "POST":
        try:
            min_count = max(1, int(request.form.get("min_confirmation_count", config.MIN_CONFIRMATION_COUNT)))
            min_score = max(0.0, min(100.0, float(request.form.get("min_score", config.MIN_SCORE))))
            cooldown = max(1.0, float(request.form.get("duplicate_cooldown_sec", config.DUPLICATE_COOLDOWN_SEC)))
            direction_enabled = request.form.get("direction_enabled") == "1"
            parking_enabled = request.form.get("parking_mode_enabled") == "1"
            free_min = max(0, int(request.form.get("parking_free_minutes", config.PARKING_FREE_MINUTES)))
            hourly_rate = max(0.0, float(request.form.get("parking_hourly_rate_byn", config.PARKING_HOURLY_RATE_BYN)))

            old_summary = (
                f"count={config.MIN_CONFIRMATION_COUNT}, score={config.MIN_SCORE}, "
                f"cooldown={config.DUPLICATE_COOLDOWN_SEC}, dir={config.DIRECTION_ENABLED}, "
                f"parking={config.PARKING_MODE_ENABLED}, rate={config.PARKING_HOURLY_RATE_BYN}"
            )
            config.MIN_CONFIRMATION_COUNT = min_count
            config.MIN_SCORE = min_score
            config.DUPLICATE_COOLDOWN_SEC = cooldown
            config.DIRECTION_ENABLED = direction_enabled
            config.PARKING_MODE_ENABLED = parking_enabled
            config.PARKING_FREE_MINUTES = free_min
            config.PARKING_HOURLY_RATE_BYN = hourly_rate

            if system:
                system.stabilizer.min_count = min_count
                system.stabilizer.min_score = min_score

            new_summary = (
                f"count={min_count}, score={min_score}, cooldown={cooldown}, "
                f"dir={direction_enabled}, parking={parking_enabled}, rate={hourly_rate}"
            )
            _audit("system", "settings", "UPDATE_SETTINGS", "parameters",
                   old_summary, new_summary, "Изменение параметров алгоритма через веб-интерфейс")
            flash("Настройки алгоритма применены и сохранены в аудите", "success")
        except (ValueError, TypeError) as e:
            flash(f"Ошибка параметров: {e}", "error")
        return redirect(url_for("settings_view"))

    videos = []
    if os.path.isdir(config.VIDEOS_DIR):
        for fname in sorted(os.listdir(config.VIDEOS_DIR)):
            if fname.lower().endswith((".mp4", ".avi", ".mkv", ".mov")):
                videos.append(fname)

    sample_frames = [
        [("1234AB-7", 82), ("1234A87", 74)],
        [("1234 AB7", 89), ("1234AB1", 61)],
        [("BY 1234AB7", 91), ("1234A8-7", 76)],
        [("1234AB7", 94), ("I234AB7", 68)],
        [("1234АВ7", 92), ("1234ZZ7", 55)],
    ]
    comp = ExperimentComparator(allowed_plates=["1234АВ7"], ground_truth_plate="1234АВ7")
    experiment_results = [r.to_dict() for r in comp.run_comparison(sample_frames)]

    return render_template(
        "settings.html",
        config=config,
        videos=videos,
        experiment_results=experiment_results,
        system_running=bool(system and system.running),
        debug_enabled=bool(system.debug.enabled) if system else config.DEBUG_MODE,
    )


def create_app(system=None):
    app._system = system
    return app


if __name__ == "__main__":
    app.run(host=config.WEB_HOST, port=config.WEB_PORT, debug=config.WEB_DEBUG)
