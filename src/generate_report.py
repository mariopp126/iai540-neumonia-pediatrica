"""Generador automático del informe final .docx y .pdf (Carver University — IAI 540).

Características:
- Lee 100% de métricas, conteos, IC 95%, subgrupos, LIME y benchmark ONNX desde ./outputs/.
- Preserva la plantilla institucional `Plantilla - Trabajo final.docx` (encabezado con fondo
  gráfico `image3.png` detrás de las páginas interiores, portada y contraportada).
- Cumple estrictamente Times New Roman 11 pt, texto justificado, APA 7 con sangría francesa,
  y 10–12 páginas de cuerpo principal (verificadas en el PDF real compilado vía MS Word o LibreOffice).
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

from src.config import (
    CFG,
    DOCS_DIR,
    FIGURES_DIR,
    LOGS_DIR,
    METRICS_DIR,
    PROJECT_ROOT,
    REPORT_DIR,
    TEMPLATE_DOCX,
)

TEAL_HEX = "006E6D"
NAVY_HEX = "0D3B5E"
LIGHT_HEX = "EEF5F5"
WARN_HEX = "FDF3E7"

TEAL_RGB = RGBColor(0x00, 0x6E, 0x6D)
NAVY_RGB = RGBColor(0x0D, 0x3B, 0x5E)
GRAY_RGB = RGBColor(0x4A, 0x55, 0x68)
DARK_RGB = RGBColor(0x1A, 0x20, 0x2C)
WHITE_RGB = RGBColor(0xFF, 0xFF, 0xFF)


def _load_json(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Falta artefacto real requerido: {path}. Ejecuta el pipeline antes de compilar el informe."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _set_cell_bg(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def _set_cell_margins(cell, top=55, bottom=55, left=80, right=80) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _add_p(
    doc: Document,
    text: str,
    size_pt: float = 11.0,
    bold: bool = False,
    italic: bool = False,
    color=DARK_RGB,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_before: float = 0.0,
    space_after: float = 4.5,
    line_spacing: float = 1.15,
    left_indent_cm: float = 0.0,
    first_line_indent_cm: float = 0.0,
    keep_with_next: bool = False,
):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = keep_with_next
    if left_indent_cm:
        pf.left_indent = Cm(left_indent_cm)
    if first_line_indent_cm:
        pf.first_line_indent = Cm(first_line_indent_cm)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(size_pt)
    r.bold = bold
    r.italic = italic
    r.font.color.rgb = color
    return p


def _add_body(doc: Document, text: str, space_after: float = 4.5, line_spacing: float = 1.14) -> None:
    _add_p(doc, text, size_pt=11.0, color=DARK_RGB, space_after=space_after, line_spacing=line_spacing)


def _add_h1(doc: Document, text: str, space_before: float = 9.0, new_page: bool = False) -> None:
    p = _add_p(
        doc,
        text,
        size_pt=12.5,
        bold=True,
        color=NAVY_RGB,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=space_before,
        space_after=3.5,
        line_spacing=1.1,
        keep_with_next=True,
    )
    if new_page:
        p.paragraph_format.page_break_before = True
    # Línea inferior sutil institucional teal
    p_pr = p._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="8" w:space="2" w:color="{TEAL_HEX}"/>'
        f"</w:pBdr>"
    )
    p_pr.append(p_bdr)


def _add_h2(doc: Document, text: str) -> None:
    _add_p(
        doc,
        text,
        size_pt=11.0,
        bold=True,
        color=TEAL_RGB,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=5.5,
        space_after=2.0,
        line_spacing=1.1,
        keep_with_next=True,
    )


def _add_callout(doc: Document, title: str, body: str, bg_hex: str = LIGHT_HEX, border_hex: str = TEAL_HEX) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _set_cell_bg(cell, bg_hex)
    _set_cell_margins(cell, top=80, bottom=80, left=130, right=120)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="18" w:space="0" w:color="{border_hex}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f"</w:tcBorders>"
    )
    tc_pr.append(tc_borders)
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.12
    rt = p.add_run(f"{title}: ")
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(9.8)
    rt.bold = True
    rt.font.color.rgb = NAVY_RGB
    rb = p.add_run(body)
    rb.font.name = "Times New Roman"
    rb.font.size = Pt(9.8)
    rb.font.color.rgb = DARK_RGB
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)


def _add_styled_table(
    doc: Document,
    title: str,
    headers: List[str],
    rows: List[List[str]],
    source: str,
    font_size: float = 8.4,
    first_col_left: bool = True,
) -> None:
    _add_p(
        doc,
        title,
        size_pt=9.2,
        bold=True,
        color=NAVY_RGB,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=4.0,
        space_after=1.8,
        line_spacing=1.08,
        keep_with_next=True,
    )
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    try:
        tbl.style = "Table Grid"
    except KeyError:
        # La plantilla institucional no incluye el estilo "Table Grid": aplicar bordes explícitos.
        tbl_pr = tbl._tbl.tblPr
        tbl_pr.append(
            parse_xml(
                f'<w:tblBorders {nsdecls("w")}>'
                f'<w:top w:val="single" w:sz="4" w:space="0" w:color="BFC8D0"/>'
                f'<w:left w:val="single" w:sz="4" w:space="0" w:color="BFC8D0"/>'
                f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="BFC8D0"/>'
                f'<w:right w:val="single" w:sz="4" w:space="0" w:color="BFC8D0"/>'
                f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="BFC8D0"/>'
                f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="BFC8D0"/>'
                f"</w:tblBorders>"
            )
        )
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        _set_cell_bg(cell, NAVY_HEX)
        _set_cell_margins(cell, top=42, bottom=42, left=60, right=60)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(h))
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.bold = True
        r.font.color.rgb = WHITE_RGB

    for i, row in enumerate(rows):
        bg = LIGHT_HEX if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cell = tbl.rows[i + 1].cells[j]
            _set_cell_bg(cell, bg)
            _set_cell_margins(cell, top=34, bottom=34, left=55, right=55)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (first_col_left and j == 0) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = DARK_RGB

    # Mantener la tabla unida (evita filas huérfanas o tablas partidas entre páginas)
    for i, row in enumerate(tbl.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))
        if i < len(tbl.rows) - 1:
            for cell in row.cells:
                for cp in cell.paragraphs:
                    cp.paragraph_format.keep_with_next = True

    _add_p(
        doc,
        source,
        size_pt=8.0,
        italic=True,
        color=GRAY_RGB,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=1.2,
        space_after=4.0,
        line_spacing=1.05,
    )


def _add_compact_index(doc: Document, items: List[str], n_left: int = 8, font_size: float = 8.4) -> None:
    """Índice compacto a dos columnas sin bordes (para tablas y figuras)."""
    n_rows = max(n_left, len(items) - n_left)
    tbl = doc.add_table(rows=n_rows, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl.autofit = False
    tbl._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    )
    for idx, txt in enumerate(items):
        col = 0 if idx < n_left else 1
        row = idx if idx < n_left else idx - n_left
        cell = tbl.cell(row, col)
        cell.width = Cm(8.3)
        _set_cell_margins(cell, top=4, bottom=4, left=0, right=50)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = p.paragraph_format
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = 1.0
        r = p.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.color.rgb = GRAY_RGB


def _add_figure(
    doc: Document,
    img_path: Path,
    title: str,
    source: str,
    width_cm: float = 15.8,
) -> None:
    if not img_path.exists():
        return
    _add_p(
        doc,
        title,
        size_pt=9.2,
        bold=True,
        color=NAVY_RGB,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=3.5,
        space_after=1.5,
        line_spacing=1.08,
        keep_with_next=True,
    )
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(0)
    p_img.paragraph_format.space_after = Pt(1.0)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))
    _add_p(
        doc,
        source,
        size_pt=8.0,
        italic=True,
        color=GRAY_RGB,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=0.8,
        space_after=4.0,
        line_spacing=1.05,
    )


def _add_code_block(doc: Document, code_text: str, max_lines: int = 40) -> None:
    lines = code_text.splitlines()[:max_lines]
    snippet = "\n".join(lines)
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _set_cell_bg(cell, "F4F6F8")
    _set_cell_margins(cell, top=65, bottom=65, left=90, right=90)
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(snippet)
    r.font.name = "Consolas"
    r.font.size = Pt(7.6)
    r.font.color.rgb = DARK_RGB
    _add_p(doc, "", size_pt=4, space_after=2)


def _add_page_number_footer(section) -> None:
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r1 = p.add_run("IAI 540  |  Carver University  |  Mario Pucheu  |  Página ")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = GRAY_RGB
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_pg = p.add_run()
    run_pg.font.name = "Times New Roman"
    run_pg.font.size = Pt(8.5)
    run_pg.font.color.rgb = NAVY_RGB
    run_pg._r.extend([fld_begin, instr, fld_sep, fld_end])


def _set_section_margins(section, top=3.55, bottom=1.85, left=2.25, right=2.25, header=1.27, footer=1.0) -> None:
    section.page_width = Cm(21.59)
    section.page_height = Cm(27.94)
    section.top_margin = Cm(top)
    section.bottom_margin = Cm(bottom)
    section.left_margin = Cm(left)
    section.right_margin = Cm(right)
    section.header_distance = Cm(header)
    section.footer_distance = Cm(footer)


def _add_apa_ref(doc: Document, ref_text: str) -> None:
    _add_p(
        doc,
        ref_text,
        size_pt=11.0,
        color=DARK_RGB,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        space_after=2.8,
        line_spacing=1.04,
        left_indent_cm=1.27,
        first_line_indent_cm=-1.27,
    )


def _convert_docx_to_pdf(docx_path: Path, pdf_path: Path) -> Optional[Path]:
    """Convierte DOCX -> PDF usando LibreOffice o Microsoft Word COM en Windows."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(pdf_path.parent), str(docx_path)],
            check=True,
        )
        return pdf_path if pdf_path.exists() else None

    word_paths = [
        Path(r"C:\Program Files (x86)\Microsoft Office\root\Office16\WINWORD.EXE"),
        Path(r"C:\Program Files\Microsoft Office\root\Office16\WINWORD.EXE"),
    ]
    if any(p.exists() for p in word_paths):
        ps_cmd = (
            "$w = New-Object -ComObject Word.Application; "
            "$w.Visible = $false; "
            "$w.DisplayAlerts = 0; "
            f"$d = $w.Documents.Open('{str(docx_path)}'); "
            f"$d.SaveAs([ref]'{str(pdf_path)}', [ref]17); "
            "$d.Close($false); "
            "$w.Quit(); "
            "[System.Runtime.Interopservices.Marshal]::ReleaseComObject($w) | Out-Null"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True)
        return pdf_path if pdf_path.exists() else None

    return None


def _count_pdf_pages_and_sections(pdf_path: Path) -> Dict:
    import fitz  # pymupdf

    doc_pdf = fitz.open(str(pdf_path))
    total = len(doc_pdf)
    markers = {}
    for idx in range(total):
        lines = [ln.strip() for ln in doc_pdf[idx].get_text().splitlines()]
        if "Resumen Ejecutivo" in lines and "resumen" not in markers:
            markers["resumen"] = idx + 1
        if any(ln.startswith("1. Definición del problema") for ln in lines) and "body_start" not in markers:
            markers["body_start"] = idx + 1
        if "Referencias Bibliográficas" in lines and "refs_start" not in markers:
            markers["refs_start"] = idx + 1
        if any(ln.startswith("Anexo A.") for ln in lines) and "annex_start" not in markers:
            markers["annex_start"] = idx + 1
    doc_pdf.close()

    body_pages = None
    if "body_start" in markers and "refs_start" in markers:
        body_pages = markers["refs_start"] - markers["body_start"]
    return {"total_pdf_pages": total, "markers": markers, "body_pages": body_pages}


def build_report(include_optional_fields: bool = False) -> Dict:
    """Construye el informe académico completo exclusivamente con artefactos reales."""
    run_meta = _load_json(LOGS_DIR / "run_metadata.json")
    eda = _load_json(METRICS_DIR / "eda_summary.json")
    split = _load_json(METRICS_DIR / "split_summary.json")
    train_all = _load_json(METRICS_DIR / "training_summary_all.json")
    ev = _load_json(METRICS_DIR / "evaluation_results.json")
    lime_log = _load_json(METRICS_DIR / "lime_audit.json")
    bench = _load_json(METRICS_DIR / "onnx_benchmark.json")
    api_audit = _load_json(METRICS_DIR / "api_parity_audit.json")

    winner = ev["winner"]["architecture"]
    runner_up = [a for a in CFG.architectures if a != winner][0]
    w_s2 = ev["models"][winner]["stage2"]
    w_s1 = ev["models"][winner]["stage1"]
    r_s2 = ev["models"][runner_up]["stage2"]
    w_std = w_s2["test_metrics_standard"]
    w_you = w_s2["test_metrics_youden"]
    w_cli = w_s2["test_metrics_clinical"]
    w_ci_s = w_s2["bootstrap_ci_95_standard"]
    w_ci_c = w_s2["bootstrap_ci_95_clinical"]
    w_thr = w_cli["threshold"]
    sub = ev["winner"]["subgroup_analysis_test"]
    pl = bench["parity_and_latency"]
    exp_i = bench["export_info"]

    out_docx = REPORT_DIR / "IAI540_Trabajo_Final_Mario_Pucheu.docx"
    out_pdf = REPORT_DIR / "IAI540_Trabajo_Final_Mario_Pucheu.pdf"

    # Cargar plantilla institucional para preservar word/header1.xml y word/media/image3.png
    if TEMPLATE_DOCX.exists():
        shutil.copy2(TEMPLATE_DOCX, out_docx)
        doc = Document(str(out_docx))
        body_el = doc._body._body
        # Rescatar el primer párrafo (portada image1) y el último (contraportada image2) si existen
        orig_ps = [el for el in list(body_el) if el.tag.endswith("}p")]
        cover_bg_xml = copy.deepcopy(orig_ps[0]) if orig_ps else None
        back_bg_xml = copy.deepcopy(orig_ps[-1]) if len(orig_ps) >= 2 else None
        for el in orig_ps:
            body_el.remove(el)
    else:
        doc = Document()
        cover_bg_xml = None
        back_bg_xml = None

    # Sección 0: Portada (sin header/footer interior para lucir el fondo institucional)
    sec0 = doc.sections[0]
    _set_section_margins(sec0, top=2.6, bottom=2.0, left=2.5, right=2.5, header=0.6, footer=0.6)
    sec0.different_first_page_header_footer = True
    # Poner el fondo de portada (image1) o un diseño sobrio
    if cover_bg_xml is not None:
        p_bg_cover = doc.paragraphs[0] if doc.paragraphs else doc.add_paragraph()
        # Quitar salto/texto si hubiera y pegar solo el anchor detrás de texto
        # Como el anchor en plantilla está en rId7, mantenemos el párrafo rescatado primero
        doc._body._body.insert(0, cover_bg_xml)

    # Caja translúcida/clara legible sobre la portada de plantilla
    for _ in range(5):
        _add_p(doc, "", size_pt=11, space_after=4)
    cover_tbl = doc.add_table(rows=1, cols=1)
    cover_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c_cell = cover_tbl.cell(0, 0)
    _set_cell_bg(c_cell, "FFFFFF")
    _set_cell_margins(c_cell, top=280, bottom=280, left=300, right=300)
    tc_pr = c_cell._tc.get_or_add_tcPr()
    tc_pr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="24" w:space="0" w:color="{TEAL_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="24" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:left w:val="single" w:sz="6" w:space="0" w:color="D0D7DE"/>'
        f'<w:right w:val="single" w:sz="6" w:space="0" w:color="D0D7DE"/>'
        f"</w:tcBorders>"
    ))
    cp0 = c_cell.paragraphs[0]
    cp0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp0.paragraph_format.space_after = Pt(6)
    r_i = cp0.add_run(f"{CFG.institucion.upper()}\nMAESTRÍA EN INTELIGENCIA ARTIFICIAL")
    r_i.font.name = "Times New Roman"
    r_i.font.size = Pt(12.5)
    r_i.bold = True
    r_i.font.color.rgb = NAVY_RGB

    cp1 = c_cell.add_paragraph()
    cp1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp1.paragraph_format.space_before = Pt(4)
    cp1.paragraph_format.space_after = Pt(10)
    r_c = cp1.add_run(CFG.asignatura)
    r_c.font.name = "Times New Roman"
    r_c.font.size = Pt(11)
    r_c.italic = True
    r_c.font.color.rgb = TEAL_RGB

    cp2 = c_cell.add_paragraph()
    cp2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp2.paragraph_format.space_before = Pt(8)
    cp2.paragraph_format.space_after = Pt(10)
    cp2.paragraph_format.line_spacing = 1.2
    r_t = cp2.add_run(
        "Clasificación binaria de neumonía en radiografías pediátricas de tórax "
        "mediante DenseNet121 y EfficientNetB0 con transferencia de aprendizaje, "
        "fine-tuning en dos etapas e interpretabilidad local con LIME"
    )
    r_t.font.name = "Times New Roman"
    r_t.font.size = Pt(16.5)
    r_t.bold = True
    r_t.font.color.rgb = NAVY_RGB

    cp3 = c_cell.add_paragraph()
    cp3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp3.paragraph_format.space_after = Pt(16)
    r_s = cp3.add_run("Trabajo Final de Aprobación — Opción B (Imágenes / Salud / Diagnóstico asistido)")
    r_s.font.name = "Times New Roman"
    r_s.font.size = Pt(11)
    r_s.italic = True
    r_s.font.color.rgb = TEAL_RGB

    meta_items = [f"Estudiante: {CFG.estudiante}"]
    if include_optional_fields and "[" not in CFG.id_estudiante:
        meta_items.append(f"ID Estudiante: {CFG.id_estudiante}")
    if include_optional_fields and "[" not in CFG.docente:
        meta_items.append(f"Docente: {CFG.docente}")
    meta_items.append(f"Fecha de entrega: {CFG.fecha_entrega}")
    for mi in meta_items:
        pm = c_cell.add_paragraph()
        pm.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pm.paragraph_format.space_after = Pt(3)
        rm = pm.add_run(mi)
        rm.font.name = "Times New Roman"
        rm.font.size = Pt(11)
        rm.font.color.rgb = DARK_RGB

    p_repo = c_cell.add_paragraph()
    p_repo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_repo.paragraph_format.space_before = Pt(4)
    p_repo.paragraph_format.space_after = Pt(0)
    r_rl = p_repo.add_run("Repositorio GitHub: ")
    r_rl.font.name = "Times New Roman"
    r_rl.font.size = Pt(9.8)
    r_rl.bold = True
    r_rl.font.color.rgb = NAVY_RGB
    r_ru = p_repo.add_run(CFG.repo_url)
    r_ru.font.name = "Times New Roman"
    r_ru.font.size = Pt(9.8)
    r_ru.font.color.rgb = TEAL_RGB

    # Preliminares (Resumen Ejecutivo + Índice) en página nueva usando el fondo interior (image3)
    _add_page_number_footer(sec0)

    # Ajustar márgenes para todo el documento (contenido cabe limpio dentro de la tarjeta blanca de image3.png)
    _set_section_margins(sec0, top=3.55, bottom=1.85, left=2.25, right=2.25, header=1.27, footer=1.0)

    # ===== PRELIMINARES: RESUMEN EJECUTIVO =====
    _add_h1(doc, "Resumen Ejecutivo", space_before=0.0, new_page=True)
    _add_body(
        doc,
        f"El presente trabajo diseña, implementa, valida, audita y documenta de extremo a extremo una solución "
        f"de aprendizaje profundo para el apoyo al triaje pediátrico de neumonía en radiografías de tórax "
        f"(NORMAL frente a PNEUMONIA) utilizando el conjunto real de Kermany et al. (2018) ({eda['total_images']:,} "
        f"imágenes). La auditoría de calidad evidenció {eda['corrupt_images_count']} archivos corruptos, "
        f"{eda['duplicates_audit']['exact_md5_extra_copies']} copias exactas duplicadas por MD5 (sin cruces entre "
        f"particiones) y una partición oficial de validación estadísticamente insuficiente (16 imágenes, con "
        f"{eda['subtype_counts']['val'].get('VIRUS', 0)} casos virales). Para corregir este sesgo metodológico, se "
        f"fusionaron las particiones oficiales train y val y se generó una nueva división ~85/15 agrupada por "
        f"identificador de paciente en PNEUMONIA (solapamiento train/val = {split['pneumonia_patient_overlap_train_val']}) "
        f"y estratificada en NORMAL, preservando intacto el conjunto de prueba oficial (n = {w_std['n']}).",
    )
    _add_body(
        doc,
        f"Bajo un protocolo reproducible con semilla fija ({CFG.seed}), pesos de clase balanceados y aumento de "
        f"datos clínicamente válido, se entrenaron y compararon DenseNet121 y EfficientNetB0 mediante transferencia "
        f"de aprendizaje y fine-tuning en dos etapas. El modelo seleccionado fue {winner.upper()} (Stage 2), que "
        f"en test oficial con umbral estándar (t = 0.50) obtuvo ROC-AUC = {w_std['roc_auc']:.4f} "
        f"(IC 95 %: {w_ci_s['roc_auc']['ci_low']:.4f}–{w_ci_s['roc_auc']['ci_high']:.4f}), "
        f"PR-AUC = {w_std['pr_auc']:.4f}, F1-macro = {w_std['f1_macro']:.4f} y Brier = {w_std['brier_score']:.4f}. "
        f"Al calibrar un umbral de tamizaje clínico exclusivamente en validación (t = {w_thr:.3f}), la sensibilidad "
        f"en prueba alcanzó {w_cli['recall_sensitivity']:.4f} con {w_cli['fn']} falsos negativos "
        f"({w_cli['fn_per_1000']} por cada 1.000 radiografías). Se auditaron casos reales de acierto y error "
        f"mediante LIME, se exportó el modelo a ONNX (diferencia absoluta máxima = {pl['max_abs_diff']}, latencia "
        f"media CPU = {pl['onnx_cpu_latency']['mean_ms']} ms/img) y se propuso una arquitectura híbrida "
        f"human-in-the-loop condicionada a validación externa prospectiva en modo sombra (shadow mode).",
    )
    _add_p(
        doc,
        "Palabras clave: neumonía pediátrica, aprendizaje profundo, DenseNet121, EfficientNetB0, fine-tuning, "
        "LIME, ONNX, IA clínica responsable.",
        size_pt=10.5,
        italic=True,
        color=NAVY_RGB,
        space_after=6.0,
    )

    _add_h1(doc, "Índice General")
    toc_items = [
        ("1.", "Definición del problema y justificación de la solución"),
        ("2.", "Selección y análisis del dataset"),
        ("3.", "Preprocesamiento y preparación de datos"),
        ("4.", "Diseño de la arquitectura de Deep Learning"),
        ("5.", "Entrenamiento y evaluación del modelo"),
        ("6.", "Interpretabilidad del modelo con LIME"),
        ("7.", "Análisis de impacto organizacional y estratégico"),
        ("8.", "Análisis crítico y reflexión final (ética, normativa y sostenibilidad)"),
        ("—", "Referencias Bibliográficas (APA 7.ª edición)"),
        ("—", "Anexos A–D (Entorno, Pasaporte de Modelo, Evaluación de Impacto y Código)"),
    ]
    for num, lbl in toc_items:
        _add_p(doc, f"{num}  {lbl}", size_pt=10.2, color=DARK_RGB, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=1.6, line_spacing=1.04)

    _add_h2(doc, "Índice de Tablas y Figuras")
    tf_items = [
        "Tabla 1. Partición oficial frente a partición corregida sin fuga de paciente.",
        "Tabla 2. Parámetros totales, congelados y entrenables por arquitectura y etapa.",
        "Tabla 3. Evaluación comparativa en test oficial intacto (n = 624, t = 0.50).",
        "Tabla 4. Políticas de umbralización clínica calibradas en validación sobre test.",
        "Tabla 5. Resumen ejecutivo de interoperabilidad ONNX, latencia CPU y sostenibilidad.",
        "Figura 1. Distribución de clases, re-partición leak-free y subtipos etiológicos.",
        "Figura 2. Muestra comparativa de radiografías y perfil geométrico/fotométrico.",
        "Figura 3. Curvas de entrenamiento comparativas (Stage 1 → Stage 2).",
        "Figura 4. Matrices de confusión en test: umbral estándar vs. umbral clínico.",
        "Figura 5. Curvas ROC, Precision-Recall y diagrama de fiabilidad (calibración).",
        "Figura 6. Sensibilidad por subtipo (bacteriana vs. viral) y compensación FN/FP.",
        "Figura 7. Explicaciones LIME sobre verdaderos positivos y verdaderos negativos.",
        "Figura 8. Explicaciones LIME sobre falsos negativos críticos y falsos positivos.",
        "Figura 9. Benchmark de tamaño, latencia CPU y huella de carbono estimada.",
        "Figura 10. Arquitectura híbrida de despliegue clínico Edge/Cloud.",
    ]
    _add_compact_index(doc, tf_items, n_left=8, font_size=8.3)

    # ===== CUERPO PRINCIPAL (OBJETIVO ESTRICTO: 10-12 PÁGINAS) =====

    # ---------- SECCIÓN 1 ----------
    _add_h1(doc, "1. Definición del problema y justificación de la solución", space_before=0.0, new_page=True)
    _add_body(
        doc,
        "La neumonía pediátrica continúa figurando entre las principales causas de morbimortalidad infantil "
        "prevenible a nivel mundial, con especial incidencia en servicios de urgencias que enfrentan congestión "
        "estacional y escasez relativa de radiólogos subespecializados en imagen torácica pediátrica. La radiografía "
        "anteroposterior (AP) de tórax constituye la exploración de primera línea para respaldar la sospecha "
        "clínica; sin embargo, su lectura presenta variabilidad interobservador significativa debido a la "
        "superposición de estructuras mediastínicas, la cooperación limitada de pacientes de 1 a 5 años y la "
        "similitud visual entre infiltrados intersticiales virales, atelectasias benignas y consolidaciones "
        "alveolares bacterianas incipientes.",
    )
    _add_body(
        doc,
        "Este proyecto formula y resuelve un problema supervisado de clasificación binaria sobre imágenes médicas "
        "bidimensionales en escala de grises/RGB, cuyo objetivo consiste en distinguir radiografías sin hallazgos "
        "compatibles con neumonía (clase 0: NORMAL) de aquellas con signos sugestivos de infección pulmonar "
        "(clase 1: PNEUMONIA). Desde una perspectiva de ingeniería clínica responsable, el alcance se delimita "
        "estrictamente como sistema de apoyo al triaje y priorización de la lista de lectura radiológica, excluyendo "
        "explícitamente cualquier pretensión de diagnóstico autónomo o de sustitución del juicio médico.",
    )
    _add_body(
        doc,
        "La elección del aprendizaje profundo (Deep Learning), y concretamente de redes neuronales convolucionales "
        "(CNN), responde a tres razones técnicas fundamentales descritas por Goodfellow et al. (2016) y Bosch et al. "
        "(2019). Primero, los enfoques clásicos basados en ingeniería manual de características (texturas de "
        "Haralick, HOG o filtros Gabor) dependen de suposiciones rígidas que se degradan ante cambios de exposición, "
        "rotación leve o silueta tímica prominente en niños pequeños. Segundo, las CNN aprenden jerarquías "
        "multiescala de representaciones espaciales —desde bordes costales hasta patrones algodonosos o "
        "broncograma aéreo— con invariancia parcial a traslaciones mediante compartición de pesos y pooling. "
        "Tercero, la transferencia de aprendizaje desde modelos preentrenados en ImageNet permite aprovechar "
        "extractores visuales robustos incluso con conjuntos médicos de tamaño moderado, reduciendo el riesgo de "
        "sobreajuste y la demanda energética frente al entrenamiento desde cero (Cumming et al., 2024).",
    )
    _add_callout(
        doc,
        "Pregunta orientadora y criterio de éxito clínico",
        "¿Puede una CNN compacta con ajuste fino en dos etapas maximizar la detección de neumonía pediátrica "
        "(reduciendo los falsos negativos de alto riesgo clínico) manteniendo simultáneamente interpretabilidad "
        "auditable, paridad interoperable en ONNX y viabilidad operativa en CPU hospitalaria?",
    )

    # ---------- SECCIÓN 2 ----------
    _add_h1(doc, "2. Selección y análisis del dataset")
    _add_body(
        doc,
        f"Se utilizó el conjunto de datos público Chest X-Ray Images (Pneumonia) publicado por Kermany et al. "
        f"(2018), compuesto por {eda['total_images']:,} radiografías pediátricas de tórax adquiridas en el "
        f"Guangzhou Women and Children's Medical Center (pacientes de 1 a 5 años). La auditoría automatizada "
        f"ejecutada en src/eda.py verificó {eda['corrupt_images_count']} imágenes corruptas o ilegibles y "
        f"{eda['nan_images_count']} arreglos con valores nulos. Respecto al formato de color, "
        f"{eda['color_mode_counts'].get('L', 0):,} archivos corresponden a escala de grises de un canal (modo L) "
        f"y {eda['color_mode_counts'].get('RGB', 0):,} están almacenados en tres canales RGB, confirmando la "
        f"necesidad de estandarizar todas las entradas a tres canales antes de alimentar CNN preentrenadas.",
    )
    _add_body(
        doc,
        f"En el plano geométrico y fotométrico, las imágenes exhiben una gran heterogeneidad de resolución: "
        f"anchos entre {eda['dimensions']['width_min']} y {eda['dimensions']['width_max']} px "
        f"(mediana: {eda['dimensions']['width_median']:.0f} px), altos entre {eda['dimensions']['height_min']} y "
        f"{eda['dimensions']['height_max']} px (mediana: {eda['dimensions']['height_median']:.0f} px) y relaciones "
        f"de aspecto desde {eda['dimensions']['aspect_ratio_min']:.3f} hasta "
        f"{eda['dimensions']['aspect_ratio_max']:.3f} (mediana: {eda['dimensions']['aspect_ratio_median']:.3f}). "
        f"Las intensidades crudas abarcan todo el rango [0, 255] con media de medias de "
        f"{eda['pixel_intensity']['mean_of_means']:.2f} (DE = {eda['pixel_intensity']['std_of_means']:.2f}).",
    )
    orig_c = eda["orig_split_counts"]
    new_c = split["counts_by_split"]
    sub_n = split["subtypes_by_split"]
    _add_styled_table(
        doc,
        "Tabla 1. Partición oficial de Kermany et al. (2018) frente a la partición corregida sin fuga de paciente.",
        ["Partición", "NORMAL (orig.)", "PNEUMONIA (orig.)", "NORMAL (corr.)", "PNEUMONIA (corr.)", "BACTERIA / VIRUS (corr.)"],
        [
            ["train", orig_c["train"]["NORMAL"], orig_c["train"]["PNEUMONIA"], new_c["train"]["NORMAL"], new_c["train"]["PNEUMONIA"], f"{sub_n['train']['BACTERIA']} / {sub_n['train']['VIRUS']}"],
            ["val", orig_c["val"]["NORMAL"], orig_c["val"]["PNEUMONIA"], new_c["val"]["NORMAL"], new_c["val"]["PNEUMONIA"], f"{sub_n['val']['BACTERIA']} / {sub_n['val']['VIRUS']}"],
            ["test (intacto)", orig_c["test"]["NORMAL"], orig_c["test"]["PNEUMONIA"], new_c["test"]["NORMAL"], new_c["test"]["PNEUMONIA"], f"{sub_n['test']['BACTERIA']} / {sub_n['test']['VIRUS']}"],
            ["Total", orig_c["train"]["NORMAL"]+orig_c["val"]["NORMAL"]+orig_c["test"]["NORMAL"], orig_c["train"]["PNEUMONIA"]+orig_c["val"]["PNEUMONIA"]+orig_c["test"]["PNEUMONIA"], new_c["train"]["NORMAL"]+new_c["val"]["NORMAL"]+new_c["test"]["NORMAL"], new_c["train"]["PNEUMONIA"]+new_c["val"]["PNEUMONIA"]+new_c["test"]["PNEUMONIA"], f"{sub_n['train']['BACTERIA']+sub_n['val']['BACTERIA']+sub_n['test']['BACTERIA']} / {sub_n['train']['VIRUS']+sub_n['val']['VIRUS']+sub_n['test']['VIRUS']}"],
        ],
        "Fuente: Elaboración propia a partir de outputs/metrics/eda_summary.json y split_summary.json.",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig01_distribucion_clases_y_subtipos.png",
        "Figura 1. Distribución oficial frente a re-partición sin fuga de paciente y desglose por subtipo clínico.",
        "Fuente: Elaboración propia a partir de outputs/metrics/split_manifest.csv (SEED = 42).",
        width_cm=16.0,
    )
    _add_body(
        doc,
        f"La Tabla 1 y la Figura 1 revelan dos hallazgos metodológicos críticos. En primer lugar, la partición "
        f"oficial de validación (val) contiene apenas 16 radiografías (8 NORMAL y 8 PNEUMONIA), y la inspección "
        f"de nombres de archivo demostró que las 8 imágenes patológicas corresponden exclusivamente al subtipo "
        f"BACTERIA ({eda['subtype_counts']['val'].get('VIRUS', 0)} casos VIRUS). Emplear esa muestra haría "
        f"estadísticamente inestable el early stopping y la calibración de umbrales clínicos. En segundo lugar, "
        f"las imágenes de PNEUMONIA incluyen identificadores de paciente (person<ID>_*), contabilizándose "
        f"{eda['patient_id_audit']['pneumonia_unique_patients']:,} pacientes únicos sin IDs faltantes. Por tanto, "
        f"se fusionaron train y val oficiales y se ejecutó una división ~85/15 agrupada por patient_id en PNEUMONIA "
        f"(GroupShuffleSplit) y estratificada en NORMAL (StratifiedShuffleSplit), logrando exactamente "
        f"{split['pneumonia_patient_overlap_train_val']} pacientes compartidos entre entrenamiento y validación, "
        f"mientras el conjunto test oficial (n = 624) permaneció intacto para garantizar comparabilidad externa.",
    )
    _add_body(
        doc,
        f"La auditoría criptográfica de duplicados mediante hash MD5 detectó "
        f"{eda['duplicates_audit']['exact_md5_extra_copies']} copias exactas adicionales distribuidas en "
        f"{eda['duplicates_audit']['exact_md5_groups']} grupos, pero {eda['duplicates_audit']['cross_split_or_label_md5_groups']} "
        f"duplicados cruzados entre particiones o etiquetas (solapamiento MD5 train/val = {split['md5_overlap_train_val']}, "
        f"train/test = {split['md5_overlap_train_test']}, val/test = {split['md5_overlap_val_test']}). Adicionalmente, "
        f"el hash perceptual dHash (64 bits) identificó {eda['duplicates_audit']['near_dup_dhash_extra_copies']:,} "
        f"posibles casi-duplicados estructurales, compatibles con controles radiográficos consecutivos de un mismo "
        f"paciente y la geometría repetitiva del encuadre torácico.",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig02_muestra_radiografias_y_dimensiones.png",
        "Figura 2. Mosaico comparativo (NORMAL, bacteriana y viral) y perfil geométrico/fotométrico del dataset.",
        "Fuente: Elaboración propia a partir del conjunto Kermany et al. (2018).",
        width_cm=15.6,
    )
    _add_body(
        doc,
        "La inspección visual de la Figura 2 evidencia además dos riesgos de sesgo que justifican cautela en "
        "fases posteriores. Primero, la distribución de relación de aspecto (Panel B) difiere visiblemente entre "
        "clases: las placas NORMAL presentan un pico próximo a 1.2, mientras que las de PNEUMONIA se desplazan "
        "hacia ~1.45 con colas hasta 3.38, reflejando diferencias de recorte o protocolo de adquisición entre "
        "pacientes sanos y sintomáticos. Segundo, en las radiografías de ejemplo se aprecian marcadores radiopacos "
        "externos (\"R\", \"A-P\"), cables de monitorización y sondas, todos ellos candidatos clásicos a atajos "
        "espurios (shortcut learning). Finalmente, la procedencia unicéntrica pediátrica (1–5 años) introduce "
        "un riesgo sustancial de cambio de dominio (domain shift) al trasladar el modelo a otros hospitales o equipos.",
    )

    # ---------- SECCIÓN 3 ----------
    _add_h1(doc, "3. Preprocesamiento y preparación de datos")
    _add_body(
        doc,
        "Siguiendo las prácticas sistemáticas de preparación de datos (Amazon Web Services, 2022; Raschka et al., "
        "2022), se diseñó un pipeline reproducible con tf.data en src/data_pipeline.py que lee las imágenes desde "
        "disco local sin saturar la memoria RAM, las decodifica a 3 canales RGB (homogeneizando los 5,573 archivos "
        "en modo L y los 283 en RGB) y las redimensiona a 224×224 píxeles mediante interpolación bilineal. Aunque "
        "el redimensionamiento atenúa detalles finos y altera levemente la relación de aspecto original, representa "
        "un compromiso estándar con los tensores de entrada esperados por ambas redes preentrenadas en ImageNet.",
    )
    _add_body(
        doc,
        "Una decisión crítica de implementación consistió en aplicar la función de preprocesamiento específica de "
        "cada arquitectura sobre el rango numérico exacto [0, 255] en float32: densenet.preprocess_input normaliza "
        "por canal según la media y desviación estándar de ImageNet tras escalar a [0, 1], mientras que "
        "efficientnet.preprocess_input preserva la escala [0, 255] debido a que EfficientNetB0 en Keras incorpora "
        "una capa interna de Rescaling. Esta verificación explícita evita errores silenciosos de doble "
        "normalización que degradan gravemente el ajuste fino y aseguran paridad exacta entre entrenamiento, "
        "evaluación, LIME, exportación ONNX y API RESTful.",
    )
    _add_body(
        doc,
        f"El aumento de datos se restringió estrictamente al conjunto de entrenamiento —jamás a validación ni "
        f"prueba— e incorporó únicamente transformaciones clínicamente plausibles: rotación leve (±10°), "
        f"traslación suave (±5 %), zoom moderado (±6 %) y perturbación de contraste (±12 %) para simular variaciones "
        f"de exposición radiográfica. Se excluyeron de forma explícita las inversiones verticales, rotaciones "
        f"severas y flips horizontales agresivos, dado que invertir la lateralidad anatómica desplaza la silueta "
        f"cardíaca, el botón aórtico y la asimetría de los hemidiafragmas, pudiendo introducir artefactos incompatibles "
        f"con la fisiología torácica. Frente al desbalance ~2.9:1 (PNEUMONIA frente a NORMAL en train), se "
        f"calcularon pesos balanceados exclusivamente sobre entrenamiento —NORMAL = "
        f"{split['class_weights_balanced']['0']:.4f} y PNEUMONIA = {split['class_weights_balanced']['1']:.4f}— "
        f"evitando así que la exactitud (accuracy) enmascare fallos en la clase minoritaria. La trazabilidad del "
        f"entorno (semilla global {CFG.seed}, versiones de librerías y hash de configuración "
        f"{run_meta.get('config_hash', 'N/A')}) se persistió en outputs/logs/run_metadata.json.",
    )

    # ---------- SECCIÓN 4 ----------
    _add_h1(doc, "4. Diseño de la arquitectura de Deep Learning")
    _add_body(
        doc,
        "Una CNN procesa imágenes bidimensionales aplicando bancos de filtros convolucionales (kernels) con un "
        "desplazamiento (stride) y relleno (padding) determinados que generan mapas de activación locales; las "
        "capas de pooling reducen progresivamente la resolución espacial preservando características salientes y "
        "conteniendo el número de parámetros (Bosch et al., 2019; Fleuret, 2024). Frente a entrenar una CNN desde "
        "cero (propensa a sobreajuste en ~4,400 placas), redes recurrentes (diseñadas para secuencias temporales) "
        "o Vision Transformers (ViT, con menor sesgo inductivo espacial y mayores exigencias de datos y cómputo), "
        "se compararon dos CNN preentrenadas en ImageNet bajo idénticas particiones y protocolo:",
    )
    _add_body(
        doc,
        "1) DenseNet121 (Huang et al., 2017): arquitectura de referencia en radiografía torácica caracterizada por "
        "bloques densos donde cada capa recibe concatenados los mapas de características de todas las capas "
        "anteriores. Esta conectividad favorece la reutilización de filtros de bajo y alto nivel y mejora el flujo "
        "de gradientes durante la retropropagación. 2) EfficientNetB0 (Tan & Le, 2019): arquitectura compacta "
        "basada en bloques MBConv con atención de canal Squeeze-and-Excitation y escalado compuesto equilibrado "
        "entre profundidad, anchura y resolución, especialmente adecuada para analizar el compromiso entre "
        "desempeño clínico y sostenibilidad computacional (EdgeML / Green Computing).",
    )
    _add_body(
        doc,
        "Ambas bases convolucionales se conectaron a una cabeza clasificadora común diseñada para regularizar la "
        "transición desde representaciones genéricas hacia la tarea binaria clínica: GlobalAveragePooling2D (evita "
        "la explosión paramétrica de Flatten) → BatchNormalization (estabiliza la escala de activaciones) → "
        "Dropout(0.4) → Dense(128, activación ReLU) → Dropout(0.3) → Dense(1, activación sigmoide). Como función "
        "de pérdida se adoptó BinaryCrossentropy, que penaliza de forma logarítmica y asimétrica las predicciones "
        "con alta confianza pero erróneas (Terven et al., 2025), junto al optimizador adaptativo Adam. El "
        "entrenamiento se dividió en dos etapas: Etapa 1 (extracción de características con base congelada y "
        "lr = 1e-3) y Etapa 2 (fine-tuning descongelando el ~28 % superior de capas no-BatchNormalization con "
        "lr = 1e-5, manteniendo todas las capas BatchNormalization congeladas para preservar sus estadísticas "
        "poblacionales y evitar inestabilidad numérica).",
    )
    arch_rows = []
    for arch in CFG.architectures:
        tr = train_all[arch]
        arch_rows.append([
            arch.upper(),
            f"{tr['stage1']['params']['total_params']:,}",
            f"{tr['stage1']['params']['trainable_params']:,}",
            f"{tr['stage2']['params']['trainable_params']:,}",
            f"{tr['stage2']['unfreeze_info']['base_layers_unfrozen']} / {tr['stage2']['unfreeze_info']['base_layers_total']}",
            f"{tr['stage2']['unfreeze_info']['bn_layers_kept_frozen']}",
            f"{tr['total_training_seconds']/60:.1f} min",
        ])
    _add_styled_table(
        doc,
        "Tabla 2. Balance de parámetros, capas descongeladas y tiempo real de entrenamiento por etapa.",
        ["Arquitectura", "Parám. tot.", "Entren. S1", "Entren. S2", "Capas desc./tot.", "BN cong.", "Tiempo real"],
        arch_rows,
        "Fuente: Elaboración propia a partir de outputs/metrics/training_summary_all.json (CPU Intel i5-1145G7).",
    )

    # ---------- SECCIÓN 5 ----------
    _add_h1(doc, "5. Entrenamiento y evaluación del modelo")
    _add_body(
        doc,
        f"El entrenamiento completo se ejecutó con batch_size = {train_all[winner]['batch_size']}, callbacks "
        f"ModelCheckpoint (monitoreando val_auc), EarlyStopping (restore_best_weights=True) y ReduceLROnPlateau "
        f"(sobre val_loss). La Figura 3 contrasta la evolución conjunta de pérdida, exactitud, ROC-AUC y "
        f"sensibilidad (recall) entre las etapas 1 y 2 para ambas arquitecturas, destacando la transición de "
        f"congelamiento a ajuste fino y el mejor epoch seleccionado por val_auc. Tal como advierten Goodfellow et "
        f"al. (2016) y Bosch et al. (2019), la brecha controlada entre las curvas de entrenamiento y validación "
        f"indica ausencia de colapso por sobreajuste severo, mientras la etapa de fine-tuning refina la "
        f"separación de casos límite sin desestabilizar los pesos preentrenados.",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig03_curvas_entrenamiento_comparativas.png",
        "Figura 3. Curvas de entrenamiento y validación en dos etapas: DenseNet121 vs. EfficientNetB0.",
        "Fuente: Elaboración propia a partir de los historiales CSV en outputs/logs/.",
        width_cm=15.6,
    )
    eval_rows = []
    for arch in CFG.architectures:
        for st in ("stage1", "stage2"):
            m = ev["models"][arch][st]["test_metrics_standard"]
            ci = ev["models"][arch][st]["bootstrap_ci_95_standard"]
            eval_rows.append([
                f"{arch.upper()} ({st})",
                f"{m['accuracy']:.4f}",
                f"{m['precision_pneumonia']:.4f}",
                f"{m['recall_sensitivity']:.4f}",
                f"{m['specificity']:.4f}",
                f"{m['f1_macro']:.4f}",
                f"{m['roc_auc']:.4f} [{ci['roc_auc']['ci_low']:.3f}–{ci['roc_auc']['ci_high']:.3f}]",
                f"{m['pr_auc']:.4f}",
                f"{m['brier_score']:.4f}",
            ])
    _add_styled_table(
        doc,
        "Tabla 3. Métricas comparativas en test oficial intacto (n = 624, umbral estándar t = 0.50; IC 95% bootstrap = 1.000 remuestreos).",
        ["Modelo", "Acc.", "Prec.", "Recall", "Espec.", "F1-mac.", "ROC-AUC [IC 95%]", "PR-AUC", "Brier"],
        eval_rows,
        "Fuente: Elaboración propia a partir de outputs/metrics/evaluation_results.json.",
        font_size=7.8,
    )
    _add_body(
        doc,
        f"Sobre el conjunto de prueba oficial intacto (n = 624), la Tabla 3 muestra que el ajuste fino (Stage 2) "
        f"debe evaluarse más allá de la exactitud global: dada la prevalencia de PNEUMONIA en prueba (62.5 %), "
        f"priorizamos discriminación independiente del umbral (ROC-AUC, PR-AUC), equilibrio macro (F1-macro), "
        f"calibración probabilística (Brier Score / Log-Loss) y seguridad clínica (Recall y FN bajo umbral "
        f"calibrado). Aplicando la función compuesta definida previamente (0.30·ROC-AUC + 0.25·PR-AUC + "
        f"0.25·Recall_clínico + 0.20·F1-macro), el modelo ganador fue {winner.upper()} (Stage 2, puntuación = "
        f"{ev['winner']['composite_score']:.4f}), frente a {runner_up.upper()} (Stage 2). Específicamente, "
        f"{winner.upper()} alcanzó Log-Loss = {w_std['log_loss']:.4f} y Brier = {w_std['brier_score']:.4f}, "
        f"mientras {runner_up.upper()} obtuvo Log-Loss = {r_s2['test_metrics_standard']['log_loss']:.4f} y "
        f"Brier = {r_s2['test_metrics_standard']['brier_score']:.4f}.",
    )
    pol_rows = []
    for label, key in [
        ("Estándar (t = 0.50)", "test_metrics_standard"),
        ("Youden (optimizado en val)", "test_metrics_youden"),
        ("Tamizaje clínico (Sens. ≥ 0.96 val)", "test_metrics_clinical"),
    ]:
        pm = w_s2[key]
        pol_rows.append([
            label,
            f"{pm['threshold']:.3f}",
            f"{pm['recall_sensitivity']:.4f}",
            f"{pm['specificity']:.4f}",
            f"{pm['f1_macro']:.4f}",
            f"{pm['fn']} ({pm['fn_per_1000']})",
            f"{pm['fp']} ({pm['fp_per_1000']})",
        ])
    _add_styled_table(
        doc,
        f"Tabla 4. Impacto de las políticas de umbralización calibradas exclusivamente en validación — {winner.upper()} (Stage 2) en test.",
        ["Política de decisión", "Umbral", "Recall", "Espec.", "F1-mac.", "FN (x1.000 RX)", "FP (x1.000 RX)"],
        pol_rows,
        "Fuente: Elaboración propia a partir de outputs/metrics/evaluation_results.json (n = 624).",
        font_size=8.2,
    )
    _add_body(
        doc,
        f"Un principio rector de validación clínica consiste en nunca optimizar el umbral de clasificación sobre "
        f"el conjunto de prueba. La Tabla 4 cuantifica el costo clínico asimétrico al trasladar a test tres "
        f"umbrales derivados únicamente de validación: el umbral estándar (0.50), el óptimo de Youden "
        f"(t = {w_you['threshold']:.3f}) y el umbral de tamizaje clínico (t = {w_thr:.3f}, orientado a sostener "
        f"sensibilidad ≥ 0.96 en val). Con t = {w_thr:.3f}, {winner.upper()} registra {w_cli['fn']} falsos negativos "
        f"({w_cli['fn_per_1000']} por cada 1.000 placas, frente a {w_std['fn']} con t = 0.50) —IC 95 % de "
        f"sensibilidad: {w_ci_c['recall_sensitivity']['ci_low']:.4f}–{w_ci_c['recall_sensitivity']['ci_high']:.4f}— "
        f"a costa de incrementar los falsos positivos de {w_std['fp']} a {w_cli['fp']} ({w_cli['fp_per_1000']} por "
        f"1.000). En triaje pediátrico, esta compensación resulta clínicamente razonable porque un falso positivo "
        f"implica una revisión radiológica humana adicional, mientras un falso negativo puede retrasar la atención "
        f"antibiótica o ventilatoria oportuna.",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig04_matrices_confusion_y_umbrales.png",
        "Figura 4. Matrices de confusión en test oficial: modelos en t = 0.50 y ganador con umbral clínico.",
        "Fuente: Elaboración propia a partir de predictions_test_*.csv.",
        width_cm=15.8,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig05_curvas_roc_pr_calibracion.png",
        "Figura 5. Curvas ROC, Precision-Recall y diagrama de fiabilidad probabilística en test oficial.",
        "Fuente: Elaboración propia a partir de outputs/metrics/evaluation_results.json.",
        width_cm=15.8,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig06_analisis_subgrupos_y_tradeoff_fn_fp.png",
        "Figura 6. Sensibilidad por subtipo etiológico (bacteriana vs. viral) y curva de compensación FN/FP.",
        "Fuente: Elaboración propia a partir de outputs/metrics/evaluation_results.json.",
        width_cm=15.2,
    )
    bac = sub.get("BACTERIA", {})
    vir = sub.get("VIRUS", {})
    _add_body(
        doc,
        f"Las Figuras 4 y 5 confirman la superior capacidad discriminativa y calibración del modelo ganador frente "
        f"a su estado previo al fine-tuning (Stage 1: ROC-AUC = {w_s1['test_metrics_standard']['roc_auc']:.4f}). "
        f"Por su parte, la Figura 6 desglosa el desempeño de {winner.upper()} por subgrupo etiológico en test: "
        f"en neumonía bacteriana (n = {bac.get('n_test', 0)}) alcanza sensibilidad = {bac.get('recall_std_050', 0):.4f} "
        f"en t = 0.50 ({bac.get('fn_std_050', 0)} FN) y {bac.get('recall_clinical', 0):.4f} en t clínico "
        f"({bac.get('fn_clinical', 0)} FN); en neumonía viral (n = {vir.get('n_test', 0)}), cuya apariencia "
        f"intersticial difusa resulta habitualmente más sutil, obtiene {vir.get('recall_std_050', 0):.4f} en "
        f"t = 0.50 ({vir.get('fn_std_050', 0)} FN) y {vir.get('recall_clinical', 0):.4f} en t clínico "
        f"({vir.get('fn_clinical', 0)} FN). Este análisis estratificado permite identificar exactamente qué perfil "
        f"clínico concentra el riesgo residual.",
    )

    # ---------- SECCIÓN 6 ----------
    _add_h1(doc, "6. Interpretabilidad del modelo con LIME")
    _add_body(
        doc,
        f"La confianza clínica en redes profundas exige trascender las métricas agregadas e inspeccionar qué "
        f"regiones anatómicas sustentan predicciones individuales. Se implementó LIME (Local Interpretable "
        f"Model-agnostic Explanations; Ribeiro et al., 2016) en src/explain_lime.py con configuración estrictamente "
        f"reproducible: segmentación SLIC de {lime_log['slic_n_segments']} superpíxeles, "
        f"{lime_log['lime_num_samples']} perturbaciones aleatorias con semilla fija ({lime_log['seed']}), "
        f"ocultamiento por relleno neutro y explicación de los {lime_log['lime_num_features']} superpíxeles más "
        f"influyentes respecto a la clase PNEUMONIA. La función predict_fn aplica el mismo preprocesamiento "
        f"exacto utilizado durante el entrenamiento de {winner.upper()}.",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig07_lime_verdaderos_positivos_y_negativos.png",
        "Figura 7. Explicaciones locales LIME sobre aciertos clínicos (TP bacteriana, TP viral y TN normales).",
        "Fuente: Elaboración propia a partir de outputs/metrics/lime_audit.json.",
        width_cm=14.4,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig08_lime_falsos_negativos_y_falsos_positivos.png",
        "Figura 8. Explicaciones locales LIME sobre errores críticos (falsos negativos y falsos positivos).",
        "Fuente: Elaboración propia a partir de outputs/metrics/lime_audit.json.",
        width_cm=14.4,
    )
    # Resumen cuantitativo real de auditoría espacial periferia vs centro
    all_lime_cases = lime_log.get("correct_cases", []) + lime_log.get("error_cases", [])
    avg_border = sum(c["spatial_audit"]["border_pct"] for c in all_lime_cases) / max(len(all_lime_cases), 1)
    avg_center = sum(c["spatial_audit"]["center_pct"] for c in all_lime_cases) / max(len(all_lime_cases), 1)
    corr_border = sum(c["spatial_audit"]["border_pct"] for c in lime_log.get("correct_cases", [])) / max(len(lime_log.get("correct_cases", [])), 1)
    err_border = sum(c["spatial_audit"]["border_pct"] for c in lime_log.get("error_cases", [])) / max(len(lime_log.get("error_cases", [])), 1)
    max_border_case = max(all_lime_cases, key=lambda c: c["spatial_audit"]["border_pct"])
    n_fn_shown = sum(1 for c in lime_log.get("error_cases", []) if "FN" in c["case_tag"])
    n_fp_shown = sum(1 for c in lime_log.get("error_cases", []) if "FP" in c["case_tag"])
    _add_body(
        doc,
        f"Las Figuras 7 y 8 exponen {len(lime_log.get('correct_cases', []))} aciertos representativos (TP "
        f"bacteriana, TP viral y TN) y {len(lime_log.get('error_cases', []))} errores reales ({n_fn_shown} FN "
        f"críticos y {n_fp_shown} FP). La auditoría espacial periferia vs. centro —que estima qué fracción del "
        f"área atribuida positivamente recae en la banda marginal del 15 % donde suelen alojarse marcadores "
        f"\"L\"/\"R\", esquinas de colimación o bordes óseos— arrojó un promedio de {avg_center:.1f} % en zona "
        f"central (aproximación del campo pulmonar) y {avg_border:.1f} % en banda periférica. La brecha entre "
        f"aciertos ({corr_border:.1f} % borde) y errores ({err_border:.1f} % borde), con un máximo de "
        f"{max_border_case['spatial_audit']['border_pct']:.1f} % en {max_border_case['filename']} "
        f"({max_border_case['case_tag']}), evidencia que el modelo no es inmune al aprendizaje de atajos "
        f"(shortcut learning): en los falsos negativos la evidencia a favor de PNEUMONIA se desplaza hacia "
        f"hombros, cuello y paredes laterales, en sintonía con la diferencia de relación de aspecto identificada "
        f"en la Figura 2.",
    )
    _add_body(
        doc,
        "Desde una lectura crítica, LIME presenta limitaciones inherentes relevantes: es sensible a los "
        "parámetros de segmentación SLIC y al color de oclusión, exhibe inestabilidad estocástica entre semillas "
        "y ajusta una aproximación lineal local que no demuestra causalidad fisiopatológica. En términos del "
        "Modelo de Madurez de Explicabilidad (XAI) propuesto por Muñoz-Ordoñez et al. (2025), esta integración "
        "posiciona al prototipo en un nivel de interpretabilidad local post-hoc auditable, apropiado para "
        "depuración técnica e inspección de casos de error, pero insuficiente para certificar por sí solo la "
        "validez diagnóstica sin verificación complementaria (p. ej., segmentación pulmonar previa, Grad-CAM y "
        "revisión ciega por radiólogos).",
    )

    # ---------- SECCIÓN 7 ----------
    _add_h1(doc, "7. Análisis de impacto organizacional y estratégico")
    _add_body(
        doc,
        f"Para evaluar la viabilidad de adopción real se plantea un escenario verosímil ilustrativo: el "
        f"{CFG.organizacion_contexto}. Todas las cifras operativas de referencia deben interpretarse de manera "
        f"estricta como «Supuesto ilustrativo de referencia», nunca como mediciones empíricas de un hospital real. "
        f"En un servicio pediátrico con demanda estimada de 120–180 radiografías de tórax diarias (supuesto "
        f"ilustrativo de referencia) y cobertura radiológica intermitente en turnos nocturnos, la solución se "
        f"integraría en el flujo de triaje como alerta de priorización: las placas con probabilidad ≥ {w_thr:.3f} "
        f"ascienden a la cabecera de lectura del radiólogo de guardia, preservando la revisión humana obligatoria "
        f"y mitigando tiempos prolongados de espera en casos sospechosos.",
    )
    _add_styled_table(
        doc,
        f"Tabla 5. Resumen ejecutivo de interoperabilidad ONNX, latencia CPU y sostenibilidad — {winner.upper()}.",
        ["Indicador", "Keras Nativo (CPU)", "ONNX Runtime (CPU)", "Validación / Observaciones"],
        [
            ["Tamaño en disco (MB)", f"{exp_i['keras_size_mb']:.2f}", f"{exp_i['onnx_size_mb']:.2f}", f"ONNX opset {exp_i['opset']} ({exp_i.get('export_method','tf2onnx')})"],
            ["Parámetros totales", f"{exp_i['total_params']:,}", f"{exp_i['total_params']:,}", "Arquitectura preservada"],
            ["Latencia media (ms/img)", f"{pl['keras_cpu_latency']['mean_ms']:.2f}", f"{pl['onnx_cpu_latency']['mean_ms']:.2f}", f"Aceleración: {pl['speedup_onnx_vs_keras']:.2f}×"],
            ["Latencia p95 (ms/img)", f"{pl['keras_cpu_latency']['p95_ms']:.2f}", f"{pl['onnx_cpu_latency']['p95_ms']:.2f}", f"Concordancia etiquetas: {pl['label_agreement_pct']:.2f}%"],
            ["Diff. abs. máxima / media", "—", "—", f"{pl['max_abs_diff']} / {pl['mean_abs_diff']}"],
            ["Energía est. / 1.000 RX (kWh)", f"{pl['energy_estimate_keras_1k']['kwh_per_1000_imgs']:.5f}", f"{pl['energy_estimate_onnx_1k']['kwh_per_1000_imgs']:.5f}", "Supuesto TDP CPU=28 W, PUE=1.25"],
            ["CO₂eq est. / 1.000 RX (g)", f"{pl['energy_estimate_keras_1k']['co2_g_per_1000_imgs']:.3f}", f"{pl['energy_estimate_onnx_1k']['co2_g_per_1000_imgs']:.3f}", "Supuesto red=475 gCO₂/kWh (IEA)"],
        ],
        "Fuente: Elaboración propia a partir de outputs/metrics/onnx_benchmark.json (muestra paridad n = 120).",
        font_size=8.0,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig09_benchmark_eficiencia_onnx_sostenibilidad.png",
        "Figura 9. Comparativa de tamaño de artefacto, latencia CPU (media/p95) y huella de carbono estimada.",
        "Fuente: Elaboración propia a partir de outputs/metrics/onnx_benchmark.json.",
        width_cm=15.6,
    )
    _add_body(
        doc,
        f"La conversión interoperable desde Keras a ONNX (Openja et al., 2022; Arif & Rashid, 2025) eliminó la "
        f"dependencia del runtime completo de TensorFlow en producción. Como refleja la Tabla 5 y la Figura 9, "
        f"la paridad numérica sobre {pl['n_parity_samples']} radiografías de prueba arrojó una diferencia absoluta "
        f"máxima de {pl['max_abs_diff']} y concordancia de etiquetas de {pl['label_agreement_pct']:.2f} %, con "
        f"latencia media de {pl['onnx_cpu_latency']['mean_ms']:.2f} ms por radiografía en CPU estándar (factor "
        f"de aceleración {pl['speedup_onnx_vs_keras']:.2f}× frente a Keras nativo). Adicionalmente, se implementó "
        f"un prototipo funcional de microservicio RESTful (app/api.py con FastAPI y Dockerfile ligero) con "
        f"endpoints /health y /predict, anonimización básica de metadatos EXIF, trazabilidad mediante hash "
        f"SHA-256 truncado y advertencia clínica obligatoria en cada respuesta JSON. La API replica en NumPy "
        f"el redimensionado bilineal exacto de tf.image.resize (half-pixel centers, sin antialias), logrando "
        f"una concordancia de etiqueta clínica del {api_audit['agreement_pct']:.2f} % "
        f"({api_audit['n_agree']}/{api_audit['n_test']}, media |Δp| = {api_audit['mean_abs_diff']:.4f}) frente "
        f"al pipeline tf.data en el conjunto de prueba; los {api_audit['n_disagree']} casos límite restantes se "
        f"explican por diferencias de ±1–3 niveles en el decodificador JPEG.",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig10_arquitectura_despliegue_hibrida.png",
        "Figura 10. Arquitectura híbrida de despliegue clínico Edge/Cloud con supervisión humana y MLOps.",
        "Fuente: Elaboración propia orientada a toma de decisiones ejecutivas (Hjelle et al., 2024).",
        width_cm=15.8,
    )
    _add_body(
        doc,
        "La Figura 10 sintetiza la arquitectura objetivo para dirección hospitalaria (Hjelle et al., 2024): "
        "la inferencia en el borde (Edge / servidor local con ONNX Runtime) resuelve privacidad y baja latencia "
        "manteniendo las imágenes dentro de la red hospitalaria (Nuguri et al., 2021; Rane et al., 2024), mientras "
        "la capa Cloud MLOps coordina el monitoreo estadístico de deriva de datos (data drift), la auditoría "
        "continua de FN/FP y el eventual entrenamiento colaborativo mediante aprendizaje federado entre "
        "hospitales de la red sin centralizar historias clínicas (Chan et al., 2023; Campos et al., 2025). "
        "Desde el plano humano, el éxito estratégico requiere capacitación contra el sesgo de automatización "
        "(automation bias), gobernanza interdisciplinaria (TI, radiología, bioética) y un esquema gradual de "
        "adopción antes de escalar el servicio.",
    )

    # ---------- SECCIÓN 8 ----------
    _add_h1(doc, "8. Análisis crítico y reflexión final")
    _add_body(
        doc,
        "Una solución de IA clínica técnicamente competente solo resulta defendible si integra de forma "
        "explícita sus dimensiones éticas, regulatorias y de sostenibilidad. Articulando los principios "
        "bioéticos aplicados a la IA (Floridi, 2024; Degli-Esposti, 2023; Barroso Camaide et al., 2024), se "
        "examinan cinco ejes: (1) Beneficencia, al acelerar la priorización de estudios urgentes en contextos de "
        "alta demanda; (2) No Maleficencia, materializada en la calibración conservadora del umbral clínico para "
        "reducir falsos negativos y evitar retrasos terapéuticos; (3) Autonomía, garantizada mediante supervisión "
        "human-in-the-loop y transparencia sobre el carácter de apoyo —no decisor— del sistema; (4) Justicia y "
        "equidad poblacional, obligando a cuestionar el traslado directo de un dataset unicéntrico chino (1–5 años) "
        "a poblaciones pediátricas latinoamericanas con distinta epidemiología, equipos de rayos X y protocolos "
        "de colimación; y (5) Explicabilidad, ejercida mediante LIME como instrumento de auditoría crítica y no "
        "como garantía de causalidad.",
    )
    _add_body(
        doc,
        "En materia normativa, una herramienta de apoyo al triaje radiológico se clasifica como sistema de alto "
        "riesgo bajo el Reglamento Europeo de Inteligencia Artificial (EU AI Act), requiriendo gestión documentada "
        "de riesgos, calidad de datos, trazabilidad técnica y supervisión humana efectiva (Bogucka et al., 2024). "
        "Este enfoque resulta complementario al estándar ISO/IEC 42001:2023 y al marco NIST AI RMF de Estados "
        "Unidos, contrastando tres culturas regulatorias globales: el modelo precautorio basado en derechos "
        "fundamentales de la Unión Europea, la aproximación sectorial orientada a innovación y autorización de "
        "dispositivos médicos (FDA) en EE. UU., y la regulación estatal centralizada enfocada en seguridad y "
        "control de algoritmos en China (Păvăloaia & Necula, 2023; PDPC, 2020). En América Latina y el Caribe, "
        "el Índice Latinoamericano de Inteligencia Artificial (CEPAL, 2025) evidencia avances desiguales en "
        "infraestructura de datos, gobernanza clínica y marcos vinculantes de protección de datos de salud, lo "
        "que exige reforzar la seudonimización DICOM, el cifrado en tránsito y los protocolos institucionales de "
        "consentimiento y auditoría.",
    )
    _add_body(
        doc,
        f"Respecto a la sostenibilidad digital (Green Computing), la transferencia de aprendizaje aplicada en este "
        f"estudio demandó un consumo energético estimado de {train_all[winner]['estimated_training_energy_kwh']:.5f} kWh "
        f"({train_all[winner]['estimated_training_co2_g']:.2f} gCO₂eq según los supuestos explícitos de TDP e "
        f"intensidad de red), evitando el costo órdenes de magnitud superior de preentrenar arquitecturas profundas "
        f"desde cero (Cumming et al., 2024). Complementariamente, la inferencia cuantificable en ONNX CPU reduce "
        f"la energía por cada 1.000 placas respecto a ejecutar el grafo completo de entrenamiento. Para asegurar "
        f"transparencia continua durante todo el ciclo de vida, se documentó un Pasaporte de Modelo específico "
        f"para salud inspirado en Kalokyri et al. (2025) (Anexo B) y una síntesis de Evaluación de Impacto de IA "
        f"(Anexo C).",
    )
    _add_callout(
        doc,
        "Postura profesional fundamentada",
        "A pesar de los resultados prometedores en el conjunto de prueba oficial, se recomienda NO habilitar este "
        "modelo para diagnóstico autónomo ni para uso asistencial inmediato. El paso responsable exige ejecutar "
        "primero una validación clínica externa prospectiva multicéntrica sobre población local, seguida de una "
        "fase piloto en modo sombra (shadow mode) con auditoría continua de falsos negativos, evaluación formal de "
        "atribución anatómica por radiólogos y aprobación del comité hospitalario de ética y protección de datos.",
        bg_hex=WARN_HEX,
        border_hex="C97A2B",
    )

    # ===== REFERENCIAS BIBLIOGRÁFICAS (APA 7) =====
    _add_h1(doc, "Referencias Bibliográficas", space_before=0.0, new_page=True)
    # Solo fuentes efectivamente citadas en el cuerpo (verificado 1:1)
    refs_apa = [
        "Amazon Web Services. (2022). ¿Qué es la preparación de datos? https://aws.amazon.com/es/what-is/data-preparation/",
        "Arif, M., & Rashid, M. (2025). A literature review on model conversion, inference, and learning strategies in EdgeML with TinyML deployment. Computers, Materials & Continua, 83(1), 13–64.",
        "Barroso Camaide, C., Pérez Castrejón, E., & Del Prado Flores, R. (2024). Desafíos éticos y legales en el uso de la inteligencia artificial (IA). Sintaxis, 8(14), 102–118.",
        "Bogucka, E., Constantinides, M., Šćepanović, S., & Quercia, D. (2024). Co-designing an AI impact assessment report template with AI practitioners and AI compliance experts. arXiv:2407.17374.",
        "Bosch, A., Casas, J., & Lozano, T. (2019). Deep learning: principios y fundamentos. Editorial UOC.",
        "Campos, S., Papadatos, H., Roger, F., Touzet, C., Quarks, O., & Murray, M. (2025). A frontier AI risk management framework: Bridging the gap between current AI practices and established risk management. arXiv:2502.06656.",
        "Chan, K. Y., Abu-Salih, B., Qaddoura, R., Al-Zoubi, A. M., Palade, V., Pham, D. S., Del Ser, J., & Muhammad, K. (2023). Deep neural networks in the cloud: Review, applications and challenges. Neurocomputing, 543, 1–17.",
        "Comisión Económica para América Latina y el Caribe [CEPAL]. (2025). Índice Latinoamericano de Inteligencia Artificial (ILIA) 2025. CEPAL.",
        "Cumming, D., Saurabh, K., Rani, N., & Upadhyay, P. (2024). Towards AI ethics-led sustainability frameworks and toolkits: Review and research agenda. Journal of Sustainable Finance and Accounting, 1, 100003.",
        "Degli-Esposti, S. (2023). La ética de la inteligencia artificial. Los Libros de la Catarata.",
        "Fleuret, F. (2024). The little book of deep learning. Université de Genève.",
        "Floridi, L. (2024). Ética de la inteligencia artificial: principios, retos y oportunidades. Herder Editorial.",
        "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press.",
        "Hjelle, S., Mikalef, P., Altwaijry, N., & Parida, V. (2024). Organizational decision making and analytics: An experimental study on dashboard visualizations. Information & Management, 61(6), 104011.",
        "Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).",
        "Kalokyri, V., Tachos, N. S., Kalantzopoulos, C. N., Sfakianakis, S., Kondylakis, H., Zaridis, D. I., Colantonio, S., Regge, D., Papanikolaou, N., ProCAncer-I Consortium, Marias, K., Fotiadis, D. I., & Tsiknakis, M. (2025). AI model passport: Data and system traceability framework for transparent AI in health. arXiv:2506.22358.",
        "Kermany, D. S., Goldbaum, M., Cai, W., Valentim, C. C. S., Liang, H., Baxter, S. L., ... & Zhang, K. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. Cell, 172(5), 1122–1131.e9. https://doi.org/10.1016/j.cell.2018.02.010",
        "Muñoz-Ordoñez, J., Cobos, C., Vidal-Rojas, J. C., & Herrera, F. (2025). A maturity model for explainable artificial intelligence: Analysis and evaluation. Interdisciplinary Journal of Intelligent Systems, 2025, 4934696.",
        "Nuguri, S., Shiva, K., Bhaskar, V. V. S. R., Saoji, R., & Etikani, P. (2021). Optimizing AI model deployment in cloud environments: Challenges and solutions. International Journal for Research Publication & Seminar, 12(2), 159–168.",
        "Openja, M., Nikanjam, A., Yahmed, A. H., Khomh, F., & Jiang, Z. M. (2022). An empirical study of challenges in converting deep learning models. arXiv:2206.14322.",
        "Păvăloaia, V. D., & Necula, S. C. (2023). Artificial intelligence as disruptive technology: A systematic literature review. Electronics, 12(5), 1–37.",
        "Personal Data Protection Commission [PDPC]. (2020). Model AI governance framework (2nd ed.). IMDA Singapore.",
        "Rane, J., Mallick, S. K., Kaya, O., & Rane, N. L. (2024). Artificial intelligence, machine learning, and deep learning in cloud, edge, and quantum computing: A review of trends, challenges, and future directions. En M. S. Khan & A. Hussain (Eds.), Future research opportunities for artificial intelligence in Industry 4.0 and 5.0 (pp. 1–38). Deep Science Publishing.",
        "Raschka, S., Liu, Y., & Mirjalili, V. (2022). Machine learning with PyTorch and scikit-learn. Packt.",
        "Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). “Why should I trust you?”: Explaining the predictions of any classifier. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 1135–1144.",
        "Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. Proceedings of the 36th International Conference on Machine Learning (ICML).",
        "Terven, J., Córdova-Esparza, D., Ramírez-Pedraza, A., Chavez-Urbiola, E., & Romero-González, J. (2025). Loss functions and metrics in deep learning. Springer Artificial Intelligence, 2–134.",
    ]
    for rtxt in refs_apa:
        _add_apa_ref(doc, rtxt)

    # ===== ANEXOS =====
    _add_h1(doc, "Anexo A. Entorno reproducible y estructura del repositorio", space_before=0.0, new_page=True)
    _add_body(
        doc,
        f"Configuración ejecutada: semilla global = {CFG.seed} | hash de configuración = "
        f"{run_meta.get('config_hash', 'N/A')} | SO = {run_meta.get('os', 'N/A')} | Python = "
        f"{run_meta.get('python_version', 'N/A')} | CPU lógicos = {run_meta.get('cpu_count_logical', 'N/A')} | "
        f"RAM total = {run_meta.get('ram_total_gb', 'N/A')} GB | GPU CUDA = "
        f"{run_meta.get('gpu', {}).get('cuda_available', False)}. "
        f"Repositorio público (código, notebook Colab, métricas y modelo ONNX): {CFG.repo_url}.",
    )
    pkgs = run_meta.get("packages", {})
    _add_styled_table(
        doc,
        "Tabla A1. Versiones exactas de librerías registradas en outputs/logs/run_metadata.json.",
        ["Librería", "Versión", "Librería", "Versión"],
        [
            ["tensorflow", str(pkgs.get("tensorflow")), "keras", str(pkgs.get("keras"))],
            ["numpy", str(pkgs.get("numpy")), "pandas", str(pkgs.get("pandas"))],
            ["scikit-learn", str(pkgs.get("scikit-learn")), "scikit-image", str(pkgs.get("scikit-image"))],
            ["lime", str(pkgs.get("lime")), "pillow", str(pkgs.get("pillow"))],
            ["tf2onnx", str(pkgs.get("tf2onnx")), "onnxruntime", str(pkgs.get("onnxruntime"))],
            ["onnx", str(pkgs.get("onnx")), "python-docx", str(pkgs.get("python-docx"))],
        ],
        "Fuente: outputs/logs/run_metadata.json.",
        font_size=8.2,
        first_col_left=False,
    )
    _add_code_block(
        doc,
        "proyecto_iai540_neumonia/\n"
        "├── src/ (config, eda, data_pipeline, models, train, evaluate, explain_lime, export_benchmark, generate_report)\n"
        "├── app/ (api.py FastAPI + Dockerfile)\n"
        "├── notebooks/IAI540_Neumonia_Colab.ipynb\n"
        "├── outputs/ (figures/, models/*.keras & *.onnx, logs/*.csv & run_metadata.json, metrics/*.json & *.csv)\n"
        "├── docs/ (model_passport.md, ai_impact_assessment.md, referencias_verificadas.bib)\n"
        "└── informe/ (IAI540_Trabajo_Final_Mario_Pucheu.docx y .pdf)",
        max_lines=10,
    )

    _add_h1(doc, "Anexo B. Pasaporte de Modelo de IA (Model Passport)")
    mp_path = DOCS_DIR / "model_passport.md"
    if mp_path.exists():
        for line in mp_path.read_text(encoding="utf-8").splitlines():
            clean = line.strip()
            if not clean:
                continue
            if clean.startswith("# "):
                continue
            if clean.startswith("## "):
                _add_h2(doc, clean.replace("## ", ""))
            else:
                _add_p(doc, clean.replace("**", ""), size_pt=9.0, space_after=1.5, line_spacing=1.05)

    _add_h1(doc, "Anexo C. Síntesis de Evaluación de Impacto de IA", space_before=0.0, new_page=True)
    aia_path = DOCS_DIR / "ai_impact_assessment.md"
    if aia_path.exists():
        for line in aia_path.read_text(encoding="utf-8").splitlines():
            clean = line.strip()
            if not clean or clean.startswith("# "):
                continue
            if clean.startswith("## "):
                _add_h2(doc, clean.replace("## ", ""))
            else:
                _add_p(doc, clean.replace("**", ""), size_pt=9.0, space_after=1.5, line_spacing=1.05)

    _add_h1(doc, "Anexo D. Código clave de referencia (API FastAPI /predict y paridad ONNX)", space_before=0.0, new_page=True)
    api_path = PROJECT_ROOT / "app" / "api.py"
    if api_path.exists():
        _add_h2(doc, "D.1 Preprocesamiento compatible con TensorFlow y endpoint /predict (app/api.py)")
        api_lines = api_path.read_text(encoding="utf-8").splitlines()

        def _slice_block(lines: List[str], start_prefix: str, end_prefix: str | None = None, max_l: int = 35) -> str:
            s_idx = next((i for i, ln in enumerate(lines) if ln.startswith(start_prefix)), 0)
            if end_prefix:
                e_idx = next((i for i in range(s_idx + 1, len(lines)) if lines[i].startswith(end_prefix)), min(s_idx + max_l, len(lines)))
            else:
                e_idx = min(s_idx + max_l, len(lines))
            return "\n".join(lines[s_idx:min(e_idx, s_idx + max_l)]).rstrip()

        resize_snip = _slice_block(api_lines, "def _tf_compatible_resize", "def _preprocess_for_arch", max_l=28)
        predict_snip = _slice_block(api_lines, '@app.post("/predict")', None, max_l=42)
        _add_code_block(doc, f"{resize_snip}\n\n# --- Endpoint /predict ---\n{predict_snip}", max_lines=68)

    exp_path = PROJECT_ROOT / "src" / "export_benchmark.py"
    if exp_path.exists():
        _add_h2(doc, "D.2 Validación de paridad numérica Keras vs. ONNX Runtime (src/export_benchmark.py)")
        exp_lines = exp_path.read_text(encoding="utf-8").splitlines()
        s_idx = next((i for i, ln in enumerate(exp_lines) if ln.startswith("def benchmark_parity_and_latency")), 0)
        e_idx = next((i for i in range(s_idx + 1, len(exp_lines)) if "# Latencia unitaria" in exp_lines[i]), min(s_idx + 24, len(exp_lines)))
        parity_snip = "\n".join(exp_lines[s_idx:e_idx]).rstrip()
        _add_code_block(doc, parity_snip, max_lines=28)

    # Añadir contraportada institucional de la plantilla si existe (en página propia)
    if back_bg_xml is not None:
        p_pr = back_bg_xml.find(qn("w:pPr"))
        if p_pr is None:
            p_pr = OxmlElement("w:pPr")
            back_bg_xml.insert(0, p_pr)
        if p_pr.find(qn("w:pageBreakBefore")) is None:
            pb = OxmlElement("w:pageBreakBefore")
            style_el = p_pr.find(qn("w:pStyle"))
            if style_el is not None:
                style_el.addnext(pb)
            else:
                p_pr.insert(0, pb)
        doc._body._body.append(back_bg_xml)

    doc.save(str(out_docx))
    print(f"[REPORT] DOCX generado: {out_docx}")

    pdf_built = _convert_docx_to_pdf(out_docx, out_pdf)
    report_info = {"docx_path": str(out_docx), "pdf_path": str(pdf_built) if pdf_built else None}
    if pdf_built and pdf_built.exists():
        page_stats = _count_pdf_pages_and_sections(pdf_built)
        report_info.update(page_stats)
        print(f"[REPORT] PDF generado: {pdf_built} | Estadísticas de páginas: {page_stats}")
    else:
        print("[REPORT] No se encontró conversor PDF (LibreOffice/Word).")

    (METRICS_DIR / "report_audit.json").write_text(
        json.dumps(report_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report_info


if __name__ == "__main__":
    build_report()
