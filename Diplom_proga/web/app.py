"""
Локальный веб-интерфейс системы контроля проезда (Блоки 5, 20, 25, 26, 27, 39, 40, 41).
Flask работает только локально на 127.0.0.1:5000.
"""

import io
import csv
import time
import os
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, Response, jsonify, flash
import cv2
import config
from database.database import Database
from filtering.normalizer import PlateNormalizer
from filtering.validator import PlateValidator


app = Flask(__name__)
app.secret_key = "local-vehicle-access-system-secret"
db = Database()
normalizer = PlateNormalizer()
validator = PlateValidator()


def _normalize_search_plate(text: str) -> str:
    """Нормализует поисковый запрос (пробелы/дефисы/латиница -> кириллица)."""
    cleaned = normalizer.normalize(text)
    return "".join(config.PLATE_LATIN_TO_CYRILLIC.get(ch, ch) for ch in cleaned)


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
    """Главная страница."""
    vehicles = db.get_all_vehicles()
    recent_passages = db.get_passages(limit=10)
    return render_template("index.html", vehicles=vehicles, passages=recent_passages)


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


@app.route("/latest_result")
def latest_result():
    """Последний результат распознавания и текущее состояние конвейера (JSON)."""
    system = getattr(app, "_system", None)
    if system:
        state = system.system_state or {}
        if system.latest_result:
            payload = dict(system.latest_result)
            payload["system_status"] = state.get("status", "IDLE")
            payload["candidate_plate"] = state.get("candidate_plate")
            payload["observations"] = state.get("observations", 0)
            return jsonify(payload)
        return jsonify({
            "plate": "-",
            "display_plate": "—",
            "access_status": None,
            "access_reason": "Ожидание транспортного средства...",
            "confidence": None,
            "score": None,
            "direction": None,
            "system_status": state.get("status", "IDLE"),
            "candidate_plate": state.get("candidate_plate"),
            "observations": state.get("observations", 0),
        })
    return jsonify({
        "plate": "-",
        "display_plate": "—",
        "access_status": None,
        "access_reason": "Система видеоконтроля не запущена",
        "confidence": None,
        "score": None,
        "direction": None,
        "system_status": "OFFLINE",
    })


# === Управление ТС (Блок 20) ===

@app.route("/vehicles")
def vehicles_list():
    vehicles = db.get_all_vehicles()
    return render_template("vehicles.html", vehicles=vehicles)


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
            flash(f"ТС {plate} добавлено", "success")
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
            flash(f"ТС {new_plate} обновлено", "success")
        else:
            flash(f"Не удалось обновить ТС (возможно, номер {new_plate} уже занят)", "error")
        return redirect(url_for("vehicles_list"))
    return render_template("vehicle_form.html", vehicle=vehicle, action="edit")


@app.route("/vehicles/delete/<plate>", methods=["POST"])
def vehicle_delete(plate):
    db.delete_vehicle(plate)
    flash(f"ТС {plate} удалено", "success")
    return redirect(url_for("vehicles_list"))


@app.route("/vehicles/block/<plate>", methods=["POST"])
def vehicle_block(plate):
    db.block_vehicle(plate)
    flash(f"ТС {plate} заблокировано", "success")
    return redirect(url_for("vehicles_list"))


@app.route("/vehicles/unblock/<plate>", methods=["POST"])
def vehicle_unblock(plate):
    db.unblock_vehicle(plate)
    flash(f"ТС {plate} разблокировано", "success")
    return redirect(url_for("vehicles_list"))


# === Журнал проездов ===

@app.route("/journal")
def journal():
    plate_raw = request.args.get("plate", "").strip()
    plate_query = _normalize_search_plate(plate_raw) if plate_raw else ""
    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()
    status_filter = request.args.get("status", "").strip()
    try:
        page = max(1, int(request.args.get("page", 1)))
    except ValueError:
        page = 1
    per_page = 20
    offset = (page - 1) * per_page

    passages = db.get_passages(
        plate=plate_query or None,
        date_from=date_from or None,
        date_to=date_to or None,
        access_status=status_filter or None,
        limit=per_page,
        offset=offset,
    )
    total = db.get_passage_count(
        plate=plate_query or None,
        date_from=date_from or None,
        date_to=date_to or None,
        access_status=status_filter or None,
    )
    total_pages = max(1, (total + per_page - 1) // per_page)

    return render_template(
        "journal.html",
        passages=passages,
        page=page,
        total_pages=total_pages,
        plate=plate_raw,
        date_from=date_from,
        date_to=date_to,
        status_filter=status_filter,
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
    plate_raw = request.args.get("plate", "").strip()
    plate_query = _normalize_search_plate(plate_raw) if plate_raw else ""
    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()
    status_filter = request.args.get("status", "").strip()

    passages = db.get_passages(
        plate=plate_query or None,
        date_from=date_from or None,
        date_to=date_to or None,
        access_status=status_filter or None,
        limit=10000,
    )

    output = io.StringIO()
    output.write("\ufeff")  # UTF-8 BOM для корректного открытия кириллицы в Excel
    writer = csv.writer(output, delimiter=";")
    writer.writerow(["ID", "Номер", "Статус", "Причина", "Уверенность (%)",
                     "Оценка", "Направление", "Время"])
    for p in passages:
        writer.writerow([
            p["id"], p["plate"], p["access_status"], p["access_reason"],
            p["confidence"], p["score"], p["direction"], p["created_at"]
        ])

    filename = f"passages_{datetime.now().strftime('%Y-%m-%d')}.csv"
    return Response(
        output.getvalue().encode("utf-8"),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.route("/journal/export_excel")
def journal_export_excel():
    """Экспорт журнала в Excel."""
    plate_raw = request.args.get("plate", "").strip()
    plate_query = _normalize_search_plate(plate_raw) if plate_raw else ""
    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()
    status_filter = request.args.get("status", "").strip()

    passages = db.get_passages(
        plate=plate_query or None,
        date_from=date_from or None,
        date_to=date_to or None,
        access_status=status_filter or None,
        limit=10000,
    )

    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

    wb = Workbook()
    ws = wb.active
    ws.title = "Журнал проездов"

    headers = ["ID", "Номер", "Статус", "Причина", "Уверенность (%)",
               "Оценка", "Направление", "Время"]
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1A1A2E", end_color="1A1A2E", fill_type="solid")
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin")
    )

    for col, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center")
        cell.border = thin_border

    allowed_fill = PatternFill(start_color="DCFCDC", end_color="DCFCDC", fill_type="solid")
    denied_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")

    for row_idx, p in enumerate(passages, 2):
        values = [
            p["id"], p["plate"], p["access_status"], p["access_reason"],
            p["confidence"], p["score"], p["direction"], p["created_at"]
        ]
        fill = allowed_fill if p["access_status"] == "ALLOWED" else denied_fill
        for col_idx, val in enumerate(values, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.border = thin_border
            if col_idx == 3:
                cell.fill = fill

    ws.column_dimensions["A"].width = 6
    ws.column_dimensions["B"].width = 14
    ws.column_dimensions["C"].width = 22
    ws.column_dimensions["D"].width = 38
    ws.column_dimensions["E"].width = 16
    ws.column_dimensions["F"].width = 10
    ws.column_dimensions["G"].width = 14
    ws.column_dimensions["H"].width = 22

    output = io.BytesIO()
    wb.save(output)
    output.seek(0)

    timestamp = datetime.now().strftime("%Y-%m-%d")
    return Response(
        output.getvalue(),
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename=passages_{timestamp}.xlsx"},
    )


def create_app(system=None):
    app._system = system
    return app


if __name__ == "__main__":
    app.run(host=config.WEB_HOST, port=config.WEB_PORT, debug=config.WEB_DEBUG)
