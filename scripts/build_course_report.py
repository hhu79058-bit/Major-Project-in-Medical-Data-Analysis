from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "course-report-draft.md"
OUTPUT = ROOT / "deliverables" / "医学数据分析课程设计报告_初稿.docx"

# Base preset: narrative_proposal. Named overrides: A4 page, Chinese academic
# fonts, black headings, and editorial-cover first page.
BODY_FONT = "宋体"
HEADING_FONT = "黑体"
ACCENT = RGBColor(31, 78, 121)
TEXT = RGBColor(0, 0, 0)
MUTED = RGBColor(89, 89, 89)


def set_font(run, name: str, size: float, bold: bool = False, color=TEXT) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("第 ")
    set_font(run, BODY_FONT, 9, color=MUTED)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, end])
    tail = paragraph.add_run(" 页")
    set_font(tail, BODY_FONT, 9, color=MUTED)


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.3)
    section.bottom_margin = Cm(2.3)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.4)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    normal.font.size = Pt(10.5)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.line_spacing = 1.333
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.first_line_indent = Pt(21)

    heading_tokens = {
        "Heading 1": (16, 18, 10),
        "Heading 2": (13, 12, 6),
        "Heading 3": (12, 8, 4),
    }
    for style_name, (size, before, after) in heading_tokens.items():
        style = doc.styles[style_name]
        style.font.name = HEADING_FONT
        style._element.rPr.rFonts.set(qn("w:eastAsia"), HEADING_FONT)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = TEXT
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.first_line_indent = Pt(0)

    for section in doc.sections:
        header = section.header.paragraphs[0]
        header.text = "广州中医药大学医学信息工程学院  |  医学数据分析课程设计"
        header.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(header.runs[0], BODY_FONT, 8.5, color=MUTED)
        add_page_number(section.footer.paragraphs[0])
        section.first_page_header.paragraphs[0].text = ""
        section.first_page_footer.paragraphs[0].text = ""


def add_cover(doc: Document) -> None:
    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("广州中医药大学医学信息工程学院")
    set_font(run, HEADING_FONT, 16, bold=True)
    p.paragraph_format.space_after = Pt(30)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("《医学数据分析课程设计》报告书")
    set_font(run, HEADING_FONT, 22, bold=True, color=ACCENT)
    p.paragraph_format.space_after = Pt(36)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("基于机器学习的胎儿健康状态分类与影响因素分析")
    set_font(run, HEADING_FONT, 18, bold=True)
    p.paragraph_format.space_after = Pt(42)

    table = doc.add_table(rows=5, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    labels = ["组长", "组员", "学号", "指导教师", "完成日期"]
    values = ["________________", "________________", "________________", "________________", "2026年____月____日"]
    for row, label, value in zip(table.rows, labels, values):
        row.cells[0].width = Cm(3.2)
        row.cells[1].width = Cm(8.8)
        row.cells[0].text = label
        row.cells[1].text = value
        for index, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell, top=100, bottom=100)
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT if index == 0 else WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.first_line_indent = Pt(0)
            set_font(paragraph.runs[0], HEADING_FONT if index == 0 else BODY_FONT, 12, bold=index == 0)
    table.style = "Table Grid"

    doc.add_paragraph()
    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note.paragraph_format.first_line_indent = Pt(0)
    run = note.add_run("课程设计报告初稿：提交前请补齐个人信息，并由小组成员逐段核验和改写")
    set_font(run, BODY_FONT, 9, color=MUTED)
    doc.add_page_break()


def add_contents(doc: Document) -> None:
    p = doc.add_paragraph("目录", style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    entries = [
        "摘要",
        "第1章 绪论",
        "第2章 研究设计",
        "第3章 单因素分析",
        "第4章 多因素分析",
        "第5章 预测模型",
        "第6章 讨论",
        "总结与展望",
        "参考文献",
        "附录：复现说明",
    ]
    for entry in entries:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(1.2)
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.space_after = Pt(5)
        run = paragraph.add_run(entry)
        set_font(run, BODY_FONT, 11)
    doc.add_page_break()


def add_inline(paragraph, text: str) -> None:
    text = text.replace("`", "")
    parts = re.split(r"(\*\*.*?\*\*)", text)
    for part in parts:
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**")
        value = part[2:-2] if bold else part
        run = paragraph.add_run(value)
        set_font(run, BODY_FONT, 10.5, bold=bold)


def add_table(doc: Document, lines: list[str]) -> None:
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    rows = [row for index, row in enumerate(rows) if index != 1]
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    total_width = 6.3
    widths = [total_width / len(rows[0])] * len(rows[0])
    if len(widths) >= 2:
        widths[0] += 0.35
        widths[-1] -= 0.35
    for row_index, values in enumerate(rows):
        for col_index, value in enumerate(values):
            cell = table.cell(row_index, col_index)
            cell.width = Inches(widths[col_index])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if col_index == 0 else WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            add_inline(paragraph, value)
            for run in paragraph.runs:
                set_font(run, BODY_FONT, 9, bold=row_index == 0)
            if row_index == 0:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "F4F6F9")
                cell._tc.get_or_add_tcPr().append(shading)
    set_repeat_table_header(table.rows[0])
    after = doc.add_paragraph()
    after.paragraph_format.space_after = Pt(2)
    after.paragraph_format.first_line_indent = Pt(0)


def add_figure(doc: Document, marker: str) -> None:
    match = re.match(r"\[\[FIGURE:(.*?)\|(.*?)\]\]", marker)
    if not match:
        return
    relative, caption = match.groups()
    path = ROOT / relative
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run()
    width = Inches(6.0 if "boxplots" not in path.name else 6.3)
    run.add_picture(str(path), width=width)
    caption_p = doc.add_paragraph()
    caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_p.paragraph_format.first_line_indent = Pt(0)
    caption_p.paragraph_format.space_before = Pt(2)
    caption_p.paragraph_format.space_after = Pt(8)
    run = caption_p.add_run(caption)
    set_font(run, BODY_FONT, 9.5)


def render_markdown(doc: Document, text: str) -> None:
    lines = text.splitlines()
    index = 0
    first_h1_seen = False
    while index < len(lines):
        raw = lines[index].strip()
        if not raw or raw.startswith(">"):
            index += 1
            continue
        if raw.startswith("[[FIGURE:"):
            add_figure(doc, raw)
            index += 1
            continue
        if raw.startswith("|"):
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            add_table(doc, table_lines)
            continue
        if raw.startswith("# "):
            heading = raw[2:].strip()
            if heading == "基于机器学习的胎儿健康状态分类与影响因素分析":
                index += 1
                continue
            if first_h1_seen and heading == "参考文献":
                doc.add_page_break()
            first_h1_seen = True
            paragraph = doc.add_paragraph(heading, style="Heading 1")
            if heading in {"摘要", "参考文献"}:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            index += 1
            continue
        if raw.startswith("## "):
            doc.add_paragraph(raw[3:].strip(), style="Heading 2")
            index += 1
            continue
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.widow_control = True
        if raw.startswith("[") and re.match(r"\[\d+\]", raw):
            paragraph.paragraph_format.left_indent = Cm(0.74)
            paragraph.paragraph_format.first_line_indent = Cm(-0.74)
            paragraph.paragraph_format.space_after = Pt(4)
        elif raw.startswith("**关键词：**"):
            paragraph.paragraph_format.first_line_indent = Pt(0)
        add_inline(paragraph, raw)
        index += 1


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    source = SOURCE.read_text(encoding="utf-8")
    doc = Document()
    configure_document(doc)
    add_cover(doc)
    add_contents(doc)
    render_markdown(doc, source)
    core = doc.core_properties
    core.title = "基于机器学习的胎儿健康状态分类与影响因素分析"
    core.subject = "医学数据分析课程设计报告初稿"
    core.author = "课程设计小组（待填写）"
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
