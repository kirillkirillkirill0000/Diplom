"""
Экспорт журнала проездов в форматах Word (.docx), PDF (.pdf), Excel (.xlsx) и CSV (.csv)
с соблюдением требований ГОСТ (А4 альбомная, поля 30/15/20/20 мм, шрифт Times New Roman,
повторяемая шапка таблиц, нумерация страниц, блок утверждения и подписи для печати).
"""

import csv
import html
import io
import os
from datetime import datetime
from typing import Optional
import config


STATUS_RU = {
    "ALLOWED": "Допущен",
    "DENIED": "Запрещён",
    "PENDING_OPERATOR": "Ожидает решения",
    "RECOGNITION_UNCERTAIN": "Не распознан",
    "SYSTEM_ERROR": "Ошибка системы",
}


def _build_report_meta(passages: list[dict], plate: str = None,
                       date_from: str = None, date_to: str = None,
                       status: str = None, direction: str = None,
                       only_edited: bool = False) -> dict:
    """Формирует единую сводку метаданных и статистику для всех форматов отчёта."""
    if date_from and date_to:
        period_str = f"с {date_from} по {date_to}"
    elif date_from:
        period_str = f"с {date_from}"
    elif date_to:
        period_str = f"по {date_to}"
    else:
        period_str = "за весь период учёта"

    filter_parts = []
    if plate:
        filter_parts.append(f"Номер: {plate}")
    if status:
        filter_parts.append(f"Статус: {STATUS_RU.get(status, status)}")
    if direction:
        filter_parts.append(f"Направление: {direction}")
    if only_edited:
        filter_parts.append("Только скорректированные вручную")
    filters_str = "; ".join(filter_parts) if filter_parts else "не заданы (все записи)"

    total = len(passages)
    allowed = sum(1 for p in passages if p.get("access_status") == "ALLOWED")
    denied = sum(1 for p in passages if p.get("access_status") == "DENIED")
    uncertain = sum(1 for p in passages if p.get("access_status") == "RECOGNITION_UNCERTAIN")
    edited = sum(1 for p in passages if p.get("is_edited"))

    return {
        "title": "ЖУРНАЛ УЧЁТА ПРОЕЗДОВ ТРАНСПОРТНЫХ СРЕДСТВ",
        "subtitle": "Автоматизированная система контроля проезда на основе компьютерного зрения",
        "period": period_str,
        "filters": filters_str,
        "generated_at": datetime.now().strftime("%d.%m.%Y %H:%M"),
        "stats_line": (
            f"Всего записей: {total} "
            f"(допущено: {allowed}; запрещено: {denied}; "
            f"не распознано: {uncertain}; исправлено вручную: {edited})"
        ),
        "total": total,
    }


def _format_rows(passages: list[dict]) -> list[list[str]]:
    """Преобразует записи БД в табличные строки для печатного отчёта."""
    rows: list[list[str]] = []
    labels = getattr(config, "PLATE_TYPE_LABELS", {})
    for idx, p in enumerate(passages, 1):
        ptype = labels.get(p.get("plate_type") or "", p.get("plate_type") or "—")
        status_label = STATUS_RU.get(p.get("access_status") or "", p.get("access_status") or "—")
        reason = p.get("access_reason") or "—"
        if p.get("is_edited") and p.get("original_plate"):
            reason = f"{reason} [испр. вручную, было: {p['original_plate']}]"
        conf = f"{p['confidence']:.0f}%" if p.get("confidence") else "—"
        score = f"{p['score']:.1f}" if p.get("score") else "—"
        metrics = f"{conf} / {score}"
        direction = p.get("direction") or "UNKNOWN"
        operator = p.get("operator_name") or "—"
        created = p.get("created_at") or "—"
        rows.append([
            str(idx),
            str(created),
            str(p.get("plate") or "—"),
            str(ptype),
            status_label,
            reason,
            metrics,
            str(direction),
            str(operator),
        ])
    return rows


def build_export_filename(ext: str, date_from: Optional[str] = None,
                          date_to: Optional[str] = None) -> str:
    """Формирует имя файла с периодом выгрузки."""
    if date_from and date_to:
        suffix = f"{date_from}_{date_to}"
    elif date_from:
        suffix = f"from_{date_from}"
    elif date_to:
        suffix = f"to_{date_to}"
    else:
        suffix = datetime.now().strftime("%Y-%m-%d")
    safe_suffix = "".join(c for c in suffix if c.isalnum() or c in ("-", "_"))
    return f"passages_{safe_suffix}.{ext}"


def export_csv(passages: list[dict]) -> bytes:
    """Экспорт журнала в CSV (UTF-8 с BOM, разделитель ';')."""
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output, delimiter=";")
    writer.writerow([
        "ID", "Номер", "Тип ТС", "Статус", "Причина", "Уверенность (%)",
        "Оценка", "Направление", "Дежурный", "Исправлен вручную", "Исходный номер", "Время"
    ])
    for p in passages:
        writer.writerow([
            p["id"], p["plate"], p.get("plate_type") or "", p["access_status"],
            p["access_reason"], p["confidence"], p["score"], p["direction"],
            p.get("operator_name") or "",
            "Да" if p.get("is_edited") else "Нет",
            p.get("original_plate") or "",
            p["created_at"],
        ])
    return output.getvalue().encode("utf-8")


def export_excel(passages: list[dict], plate: str = None,
                 date_from: str = None, date_to: str = None,
                 status: str = None, direction: str = None,
                 only_edited: bool = False) -> bytes:
    """Экспорт журнала в таблицу Excel (.xlsx) с оформлением для печати (Times New Roman, А4)."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

    meta = _build_report_meta(passages, plate, date_from, date_to, status, direction, only_edited)
    rows = _format_rows(passages)

    wb = Workbook()
    ws = wb.active
    ws.title = "Журнал проездов"

    # Настройка печати А4 альбомная, все столбцы на 1 лист по ширине
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.page_margins.left = 1.18   # ~30 мм
    ws.page_margins.right = 0.59  # ~15 мм
    ws.page_margins.top = 0.79    # ~20 мм
    ws.page_margins.bottom = 0.79

    thin_side = Side(style="thin", color="000000")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    font_title = Font(name="Times New Roman", size=14, bold=True, color="000000")
    font_meta = Font(name="Times New Roman", size=11, color="000000")
    font_hdr = Font(name="Times New Roman", size=10, bold=True, color="000000")
    font_cell = Font(name="Times New Roman", size=10, color="000000")
    hdr_fill = PatternFill(start_color="EFEFEF", end_color="EFEFEF", fill_type="solid")

    ws.merge_cells("A1:I1")
    ws["A1"] = meta["title"]
    ws["A1"].font = font_title
    ws["A1"].alignment = Alignment(horizontal="center", vertical="center")

    ws.merge_cells("A2:I2")
    ws["A2"] = f"Период: {meta['period']} | Фильтры: {meta['filters']}"
    ws["A2"].font = font_meta

    ws.merge_cells("A3:I3")
    ws["A3"] = f"Сформировано: {meta['generated_at']} | {meta['stats_line']}"
    ws["A3"].font = font_meta

    headers = ["№", "Дата и время", "Гос. номер", "Категория ТС",
               "Решение", "Причина / примечание", "Увер. / Score", "Напр.", "Дежурный"]
    header_row = 5
    for col_idx, text in enumerate(headers, 1):
        c = ws.cell(row=header_row, column=col_idx, value=text)
        c.font = font_hdr
        c.fill = hdr_fill
        c.border = border
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    ws.print_title_rows = f"1:{header_row}"

    for r_offset, row_vals in enumerate(rows, 1):
        r_num = header_row + r_offset
        for col_idx, val in enumerate(row_vals, 1):
            c = ws.cell(row=r_num, column=col_idx, value=val)
            c.font = font_cell
            c.border = border
            horiz = "center" if col_idx in (1, 3, 5, 7, 8) else "left"
            c.alignment = Alignment(horizontal=horiz, vertical="center", wrap_text=True)

    sign_row = header_row + len(rows) + 2
    ws.merge_cells(f"A{sign_row}:I{sign_row}")
    ws[f"A{sign_row}"] = "Ответственное лицо (оператор КПП): __________________ / __________________ /"
    ws[f"A{sign_row}"].font = font_meta

    widths = {"A": 5, "B": 19, "C": 13, "D": 20, "E": 15, "F": 38, "G": 13, "H": 9, "I": 24}
    for col_letter, width in widths.items():
        ws.column_dimensions[col_letter].width = width

    output = io.BytesIO()
    wb.save(output)
    return output.getvalue()


def _add_word_page_number_footer(section) -> None:
    """Добавляет в нижний колонтитул Word нумерацию 'Страница X из Y' шрифтом Times New Roman."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    def _append_field(paragraph, field_name: str):
        r = paragraph.add_run()
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = f" {field_name} "
        fld_sep = OxmlElement("w:fldChar")
        fld_sep.set(qn("w:fldCharType"), "separate")
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        r._r.append(fld_begin)
        r._r.append(instr)
        r._r.append(fld_sep)
        r._r.append(fld_end)

    r1 = p.add_run("Страница ")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(10)
    _append_field(p, "PAGE")
    r2 = p.add_run(" из ")
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(10)
    _append_field(p, "NUMPAGES")


def export_word(passages: list[dict], plate: str = None,
                date_from: str = None, date_to: str = None,
                status: str = None, direction: str = None,
                only_edited: bool = False) -> bytes:
    """
    Экспорт журнала в Word (.docx) по требованиям ГОСТ:
    А4 альбомная, поля 30/15/20/20 мм, Times New Roman, повторяемая шапка, подпись.
    """
    from docx import Document
    from docx.shared import Mm, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.section import WD_ORIENT
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    meta = _build_report_meta(passages, plate, date_from, date_to, status, direction, only_edited)
    rows = _format_rows(passages)

    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Mm(297)
    section.page_height = Mm(210)
    section.left_margin = Mm(30)
    section.right_margin = Mm(15)
    section.top_margin = Mm(20)
    section.bottom_margin = Mm(20)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGBColor(0, 0, 0)

    _add_word_page_number_footer(section)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(2)
    r_sub = p_sub.add_run(meta["subtitle"])
    r_sub.font.name = "Times New Roman"
    r_sub.font.size = Pt(11)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(8)
    r_title = p_title.add_run(meta["title"])
    r_title.bold = True
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(14)

    for label, val in [
        ("Период отчёта: ", meta["period"]),
        ("Применённые фильтры: ", meta["filters"]),
        ("Дата формирования: ", meta["generated_at"]),
        ("Сводка: ", meta["stats_line"]),
    ]:
        pm = doc.add_paragraph()
        pm.paragraph_format.space_before = Pt(0)
        pm.paragraph_format.space_after = Pt(2)
        rl = pm.add_run(label)
        rl.bold = True
        rl.font.name = "Times New Roman"
        rl.font.size = Pt(11)
        rv = pm.add_run(val)
        rv.font.name = "Times New Roman"
        rv.font.size = Pt(11)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    headers = ["№", "Дата и время", "Гос. номер", "Категория ТС",
               "Решение", "Причина / примечание", "Увер. / Score", "Напр.", "Дежурный"]
    col_widths_mm = [10, 32, 22, 30, 22, 66, 22, 16, 32]  # Сумма = 252 мм (297 - 30 - 15)

    table = doc.add_table(rows=1 + max(len(rows), 1), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = False

    # Повтор шапки таблицы на каждой странице
    hdr_row = table.rows[0]
    tr_pr = hdr_row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))
    tr_pr.append(OxmlElement("w:cantSplit"))

    for i, text in enumerate(headers):
        cell = hdr_row.cells[i]
        cell.width = Mm(col_widths_mm[i])
        shading = OxmlElement("w:shd")
        shading.set(qn("w:fill"), "EFEFEF")
        cell._tc.get_or_add_tcPr().append(shading)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(text)
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(10)

    if not rows:
        empty_row = table.rows[1]
        empty_row.cells[0].merge(empty_row.cells[-1])
        p = empty_row.cells[0].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run("За выбранный период записей не найдено.")
        run.font.name = "Times New Roman"
        run.font.size = Pt(10)
    else:
        for r_idx, row_vals in enumerate(rows, 1):
            t_row = table.rows[r_idx]
            r_pr = t_row._tr.get_or_add_trPr()
            r_pr.append(OxmlElement("w:cantSplit"))
            for c_idx, val in enumerate(row_vals):
                cell = t_row.cells[c_idx]
                cell.width = Mm(col_widths_mm[c_idx])
                p = cell.paragraphs[0]
                p.alignment = (
                    WD_ALIGN_PARAGRAPH.CENTER if c_idx in (0, 2, 4, 6, 7)
                    else WD_ALIGN_PARAGRAPH.LEFT
                )
                p.paragraph_format.space_before = Pt(1.5)
                p.paragraph_format.space_after = Pt(1.5)
                run = p.add_run(val)
                run.font.name = "Times New Roman"
                run.font.size = Pt(10)

    p_sign = doc.add_paragraph()
    p_sign.paragraph_format.space_before = Pt(14)
    p_sign.paragraph_format.keep_with_next = True
    rs = p_sign.add_run(
        "Ответственное лицо (оператор КПП): __________________ / ______________________ /          "
        "Дата: «___» ____________ 20___ г."
    )
    rs.font.name = "Times New Roman"
    rs.font.size = Pt(11)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def export_pdf(passages: list[dict], plate: str = None,
               date_from: str = None, date_to: str = None,
               status: str = None, direction: str = None,
               only_edited: bool = False) -> bytes:
    """
    Экспорт журнала в PDF (.pdf) по ГОСТ с использованием системного шрифта Times New Roman,
    полями 30/15/20/20 мм (А4 альбомная), повторяемой шапкой таблицы и нумерацией страниц.
    """
    import pymupdf

    meta = _build_report_meta(passages, plate, date_from, date_to, status, direction, only_edited)
    rows = _format_rows(passages)

    if rows:
        body_rows_html = "\n".join(
            "<tr>"
            f"<td class='c'>{html.escape(r[0])}</td>"
            f"<td>{html.escape(r[1])}</td>"
            f"<td class='c b'>{html.escape(r[2])}</td>"
            f"<td>{html.escape(r[3])}</td>"
            f"<td class='c'>{html.escape(r[4])}</td>"
            f"<td>{html.escape(r[5])}</td>"
            f"<td class='c'>{html.escape(r[6])}</td>"
            f"<td class='c'>{html.escape(r[7])}</td>"
            f"<td>{html.escape(r[8])}</td>"
            "</tr>"
            for r in rows
        )
    else:
        body_rows_html = "<tr><td colspan='9' class='c'>За выбранный период записей не найдено.</td></tr>"

    fonts_dir = r"C:\Windows\Fonts"
    has_times = os.path.exists(os.path.join(fonts_dir, "times.ttf"))
    font_css = (
        "@font-face { font-family: 'TimesGOST'; src: url('times.ttf'); }\n"
        "@font-face { font-family: 'TimesGOST'; font-weight: bold; src: url('timesbd.ttf'); }"
        if has_times else ""
    )
    font_family = "'TimesGOST', 'Times New Roman', serif"

    doc_html = f"""
    <html>
    <head>
    <style>
        {font_css}
        body {{
            font-family: {font_family};
            font-size: 11pt;
            color: #000000;
            line-height: 1.25;
        }}
        .sub {{ text-align: center; font-size: 11pt; margin-bottom: 2pt; }}
        .title {{ text-align: center; font-size: 14pt; font-weight: bold; margin-bottom: 10pt; }}
        .meta {{ font-size: 11pt; margin-bottom: 2pt; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 8pt;
            font-size: 9.5pt;
        }}
        th, td {{
            border: 0.6pt solid #000000;
            padding: 3.5pt 4pt;
            vertical-align: middle;
        }}
        th {{
            background-color: #efefef;
            font-weight: bold;
            text-align: center;
        }}
        tr {{ break-inside: avoid; }}
        .c {{ text-align: center; }}
        .b {{ font-weight: bold; }}
        .sign {{
            margin-top: 16pt;
            font-size: 11pt;
            break-inside: avoid;
        }}
    </style>
    </head>
    <body>
        <div class="sub">{html.escape(meta['subtitle'])}</div>
        <div class="title">{html.escape(meta['title'])}</div>
        <div class="meta"><b>Период отчёта:</b> {html.escape(meta['period'])}</div>
        <div class="meta"><b>Применённые фильтры:</b> {html.escape(meta['filters'])}</div>
        <div class="meta"><b>Дата формирования:</b> {html.escape(meta['generated_at'])}</div>
        <div class="meta"><b>Сводка:</b> {html.escape(meta['stats_line'])}</div>

        <table>
            <thead>
                <tr>
                    <th style="width: 4%;">№</th>
                    <th style="width: 12%;">Дата и время</th>
                    <th style="width: 9%;">Гос. номер</th>
                    <th style="width: 12%;">Категория ТС</th>
                    <th style="width: 10%;">Решение</th>
                    <th style="width: 26%;">Причина / примечание</th>
                    <th style="width: 9%;">Увер. / Score</th>
                    <th style="width: 6%;">Напр.</th>
                    <th style="width: 12%;">Дежурный</th>
                </tr>
            </thead>
            <tbody>
                {body_rows_html}
            </tbody>
        </table>

        <div class="sign">
            Ответственное лицо (оператор КПП): __________________ / ______________________ /
            &nbsp;&nbsp;&nbsp;&nbsp;Дата: «___» ____________ 20___ г.
        </div>
    </body>
    </html>
    """

    archive = pymupdf.Archive(fonts_dir) if has_times else None
    story = pymupdf.Story(html=doc_html, archive=archive)

    raw_buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(raw_buf)
    mediabox = pymupdf.paper_rect("a4-l")  # 842 x 595 pt (297 x 210 мм)
    # Поля ГОСТ: слева 30 мм (~85 pt), справа 15 мм (~42.5 pt), сверху/снизу 20 мм (~56.7 pt)
    where = mediabox + (85.0, 56.7, -42.5, -56.7)

    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()

    # Проставляем сквозную нумерацию страниц 'Страница X из Y' шрифтом Times New Roman
    pdf_doc = pymupdf.open("pdf", raw_buf.getvalue())
    total_pages = len(pdf_doc)
    times_font_path = os.path.join(fonts_dir, "times.ttf")
    for idx, page in enumerate(pdf_doc, 1):
        footer_rect = pymupdf.Rect(85.0, mediabox.height - 42.0, mediabox.width - 42.5, mediabox.height - 18.0)
        label = f"Страница {idx} из {total_pages}"
        if os.path.exists(times_font_path):
            page.insert_font(fontname="times_gost", fontfile=times_font_path)
            page.insert_textbox(
                footer_rect, label, fontsize=9.5, fontname="times_gost",
                align=pymupdf.TEXT_ALIGN_RIGHT, color=(0, 0, 0)
            )
        else:
            page.insert_textbox(
                footer_rect, label, fontsize=9.5, fontname="times",
                align=pymupdf.TEXT_ALIGN_RIGHT, color=(0, 0, 0)
            )

    out_buf = io.BytesIO()
    pdf_doc.save(out_buf)
    pdf_doc.close()
    return out_buf.getvalue()
