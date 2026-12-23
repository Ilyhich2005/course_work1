"""Сборка Word-черновика из простого Markdown без изменения расчётного ядра.

Зависимость python-docx устанавливается отдельно по requirements-report.txt.
Поддерживаются заголовки, абзацы, таблицы, формулы и @figure путь | подпись.
Пагинация определяется Word, а не числом символов или ручными вставками.
"""

import argparse
from pathlib import Path
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parent.parent


def _field(paragraph, instruction: str) -> None:
    """Вставить редактируемое поле Word, обновляемое при открытии/сборке PDF."""
    run = paragraph.add_run()
    for tag, text in (("begin", None), ("instruction", instruction), ("separate", None), ("end", None)):
        if tag == "instruction":
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = text
        else:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), tag)
        run._r.append(element)


def _bookmark(paragraph, name: str, index: int) -> None:
    """Отметить границу основного текста для измерения страниц в Word."""
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(index))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(index))
    paragraph._p.insert(0, start)
    paragraph._p.append(end)


def _set_font(style, size: int = 14) -> None:
    """Установить Times New Roman для латиницы и кириллицы."""
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for attribute in list(fonts.attrib):
        if 'theme' in attribute.lower():
            del fonts.attrib[attribute]
    for name in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn("w:" + name), "Times New Roman")


def build_document(source: Path, output: Path) -> Path:
    """Собрать DOCX без титула; основной текст, источники и содержание разделены."""
    if output.exists():
        raise FileExistsError(f"Файл уже существует, перезапись запрещена: {output}")
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin, section.right_margin = Cm(3), Cm(1.5)
    section.top_margin, section.bottom_margin = Cm(2), Cm(2)
    section.footer_distance = Cm(1)
    normal = document.styles["Normal"]
    _set_font(normal)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.first_line_indent = Cm(1.25)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.widow_control = True
    for name in ("Heading 1", "Heading 2", "Heading 3"):
        style = document.styles[name]
        _set_font(style)
        style.font.bold = True
        style.paragraph_format.first_line_indent = Cm(0)
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(12)
        style.paragraph_format.line_spacing = 1.5
        style.paragraph_format.keep_with_next = True
    document.styles["Heading 1"].paragraph_format.page_break_before = True
    document.styles["Heading 1"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for name in ("Caption", "TOC Heading"):
        _set_font(document.styles[name], 12 if name == "Caption" else 14)
        document.styles[name].paragraph_format.first_line_indent = Cm(0)
    document.styles["Caption"].font.bold = False
    document.styles["Caption"].font.italic = False
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.first_line_indent = Cm(0)
    _field(footer, " PAGE ")
    p = document.add_paragraph("СОДЕРЖАНИЕ")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.runs[0].bold = True
    p = document.add_paragraph("Рабочий черновик для проверки структуры и объёма. Титульный лист добавляется отдельно. Замечания о непроверенных положениях сохранены в тексте.")
    p.paragraph_format.first_line_indent = Cm(0)
    for run in p.runs:
        run.font.size = Pt(12)
    _field(document.add_paragraph(), ' TOC \\o "1-2" \\h \\z \\u ')
    lines = source.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("<!--"):
            continue
        if line.startswith("#"):
            match = re.match(r"^(#{1,3}) (.+)$", line)
            if not match:
                raise ValueError(f"Неверный заголовок: {line}")
            level, title = len(match.group(1)), match.group(2)
            paragraph = document.add_heading(title, level=level)
            if title == "ВВЕДЕНИЕ":
                _bookmark(paragraph, "body_start", 1)
            if title == "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ":
                _bookmark(paragraph, "sources_start", 2)
            continue
        if line.startswith("@figure "):
            path, caption = line[8:].split(" | ", 1)
            image = (ROOT / path).resolve()
            if not image.is_relative_to(ROOT):
                raise ValueError("Изображение должно находиться внутри проекта.")
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.add_run().add_picture(str(image), width=Cm(15.2))
            paragraph.paragraph_format.keep_with_next = True
            paragraph = document.add_paragraph(caption, style="Caption")
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            continue
        if line.startswith("| "):
            rows = [line]
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(lines[index].strip())
                index += 1
            cells = [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]
            cells = [row for row in cells if not all(re.fullmatch(r"[:\- ]+", cell) for cell in row)]
            table = document.add_table(rows=0, cols=len(cells[0]))
            table.style = "Table Grid"
            for number, row in enumerate(cells):
                if len(row) != len(cells[0]):
                    raise ValueError("Разная ширина строк таблицы.")
                actual_row = table.add_row()
                if number == 0:
                    actual_row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
                actual_row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
                for cell, text in zip(actual_row.cells, row):
                    cell.text = text
                    p = cell.paragraphs[0]
                    p.paragraph_format.first_line_indent = Cm(0)
                    p.paragraph_format.line_spacing = 1
                    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    for run in p.runs:
                        run.font.size = Pt(12)
                        run.bold = number == 0
            continue
        if line.startswith("$$ "):
            paragraph = document.add_paragraph(line[3:])
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_before = Pt(6)
            paragraph.paragraph_format.space_after = Pt(6)
            continue
        if line.startswith("@caption "):
            p = document.add_paragraph(line[9:], style="Caption")
            p.paragraph_format.keep_with_next = True
            continue
        paragraph = document.add_paragraph(line)
        if re.match(r"^\[\d+\] ", line):
            # URL не должен создавать чрезмерные пробелы при выравнивании по ширине.
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.first_line_indent = Cm(0)
    document.core_properties.title = "Каплан–Мейер при правом цензурировании: рабочий черновик"
    document.core_properties.subject = "Черновик курсовой; без титульного листа"
    document.core_properties.comments = "Пагинация проверяется Word; непроверенные литературные вопросы отмечены явно."
    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(output))
    return output


def main() -> None:
    """Разобрать пути и собрать новую версию Word-документа."""
    parser = argparse.ArgumentParser(description="Сборка Word-черновика курсовой.")
    parser.add_argument("--source", type=Path, default=ROOT / "report/draft/coursework.md")
    parser.add_argument("--output", type=Path, default=ROOT / "report/coursework_draft_v1.docx")
    args = parser.parse_args()
    print(build_document(args.source, args.output))


if __name__ == "__main__":
    main()
