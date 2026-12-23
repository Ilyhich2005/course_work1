"""Отдельные проверки Word-сборщика; требуют необязательного python-docx.

Запуск с PYTHONPATH=out/report-build-tools, статистическое ядро не затрагивается.
"""

from pathlib import Path
import zipfile

import pytest

pytest.importorskip("docx", reason="Инструменты отчёта устанавливаются отдельно")
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm

from src.build_coursework import build_document


@pytest.fixture
def source(tmp_path):
    """Создать короткий материал с границами основного текста."""
    path = tmp_path / "source.md"
    path.write_text("# ВВЕДЕНИЕ\n\nТекст введения.\n\n# 1. ГЛАВА\n\n## 1.1. Раздел\n\n$$ S(t)=1−F(t). (1.1)\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n\n# ЗАКЛЮЧЕНИЕ\n\nИтоги.\n\n# СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ\n\n[1] Источник.\n", encoding="utf-8")
    return path


def test_page_geometry_and_body_style(source, tmp_path):
    """Проверить A4, поля, кегль, интервал, абзац и шрифт без темы Word."""
    doc = Document(build_document(source, tmp_path / "test.docx"))
    sec = doc.sections[0]
    assert abs(sec.page_width - Cm(21)) < 1000
    assert abs(sec.page_height - Cm(29.7)) < 1000
    assert abs(sec.left_margin - Cm(3)) < 1000
    assert abs(sec.right_margin - Cm(1.5)) < 1000
    assert abs(sec.top_margin - Cm(2)) < 1000
    style = doc.styles["Normal"]
    assert style.font.size.pt == 14
    assert style.paragraph_format.line_spacing == 1.5
    assert abs(style.paragraph_format.first_line_indent - Cm(1.25)) < 1000
    for name in ["Normal", "Heading 1", "Heading 2", "Caption"]:
        fonts = doc.styles[name].element.rPr.rFonts
        assert fonts.get(qn("w:hAnsi")) == "Times New Roman"
        assert not any("theme" in key.lower() for key in fonts.attrib)
    assert str(doc.styles["Caption"].font.color.rgb) == "000000"


def test_fields_bookmarks_and_table(source, tmp_path):
    """Поле содержания, нумерация, закладки и таблица остаются редактируемыми."""
    path = build_document(source, tmp_path / "test.docx")
    with zipfile.ZipFile(path) as package:
        xml = package.read("word/document.xml").decode()
        footer = package.read("word/footer1.xml").decode()
    assert "TOC" in xml and "PAGE" in footer
    assert 'w:name="body_start"' in xml and 'w:name="sources_start"' in xml
    doc = Document(path)
    assert doc.paragraphs[0].text == "СОДЕРЖАНИЕ"
    assert len(doc.tables) == 1 and len(doc.tables[0].rows) == 2
    assert doc.tables[0].cell(1, 1).text == "2"
    assert doc.paragraphs[-1].alignment == WD_ALIGN_PARAGRAPH.LEFT


def test_do_not_overwrite(source, tmp_path):
    """Повторная сборка требует нового имени и не меняет существующий DOCX."""
    path = build_document(source, tmp_path / "test.docx")
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        build_document(source, path)
    assert path.read_bytes() == original


def test_unequal_table_rows(tmp_path):
    """Ошибочная таблица не сохраняется как готовый документ."""
    source = tmp_path / "bad.md"
    source.write_text("| A | B |\n| 1 |\n", encoding="utf-8")
    output = tmp_path / "bad.docx"
    with pytest.raises(ValueError):
        build_document(source, output)
    assert not output.exists()


def test_missing_figure(tmp_path):
    """Отсутствие рисунка не превращается в молчаливую потерю иллюстрации."""
    source = tmp_path / "missing.md"
    source.write_text("@figure figures/no-such-file.png | Подпись", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        build_document(source, tmp_path / "missing.docx")
