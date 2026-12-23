"""Проверки полного анализа, сохранения и защиты предыдущих запусков."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from src.analysis import analyze_csv, default_run_name, save_analysis
from src.main import main


ATOL = 1e-12


def test_save_manual_and_reproduce(tmp_path):
    """Один расчёт создаёт шесть файлов; другой запуск воспроизводит их байты."""
    result = analyze_csv("data/manual.csv", method="normal", tau=4.5, time_unit="часы")
    first = save_analysis(result, "first", tmp_path / "out", tmp_path / "figures")
    second = save_analysis(result, "second", tmp_path / "out", tmp_path / "figures")
    assert set(first) == {"table", "calculation", "observations", "summary_json", "summary_text", "figure"}
    for key in first:
        assert first[key].is_file()
        assert first[key].read_bytes() == second[key].read_bytes()
    table = pd.read_csv(first["table"])
    assert_allclose(table["survival"], [0.8, 0.6, 0.3, 0], atol=ATOL, rtol=0)
    assert np.isnan(table["lower"].iloc[-1])
    assert "недоступен" in table["interval_status"].iloc[-1]
    calculation = pd.read_csv(first["calculation"])
    observations = pd.read_csv(first["observations"])
    assert_allclose(calculation["survival"], table["survival"], atol=ATOL, rtol=0)
    assert_allclose(calculation["variance"], table["variance"], atol=ATOL, rtol=0)
    assert np.isnan(calculation["greenwood_term"].iloc[-1])
    assert observations.shape[0] == 5
    assert observations["n_censored"].sum() == 1
    summary = json.loads(first["summary_json"].read_text(encoding="utf-8"))
    assert summary["n"] == 5
    assert summary["n_failures"] == 4
    assert summary["n_censored"] == 1
    assert summary["censoring_fraction"] == pytest.approx(0.2, abs=ATOL, rel=0)
    assert summary["median"] == 4
    assert summary["rmst"] == pytest.approx(3.15, abs=ATOL, rel=0)
    assert summary["tau"] == 4.5
    assert summary["time_unit"] == "часы"
    assert summary["method"] == "normal"
    assert summary["df"] is None
    assert summary["interval_available_count"] == 3
    assert summary["interval_unavailable_count"] == 1
    assert "Медиана: 4" in first["summary_text"].read_text(encoding="utf-8")
    assert first["figure"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("flags", [[1, 1], [0]])
def test_empty_intervals_and_json_null(tmp_path, flags):
    """Недоступные характеристики записываются как null, а не нестандартный NaN."""
    source = tmp_path / "data.csv"
    pd.DataFrame({"time": list(range(1, len(flags) + 1)), "censored": flags}).to_csv(source, index=False)
    result = analyze_csv(source)
    paths = save_analysis(result, "boundary", tmp_path / "out", tmp_path / "figures")
    text = paths["summary_json"].read_text(encoding="utf-8")

    def reject_constant(value):
        """Не допускать нестандартные числовые константы JSON, но разрешать их упоминание в тексте."""
        pytest.fail(f"Нестандартное число JSON: {value}")

    summary = json.loads(text, parse_constant=reject_constant)
    if flags == [1, 1]:
        assert summary["median"] is None
        assert summary["rmst"] == 2
        assert pd.read_csv(paths["table"]).empty
        assert pd.read_csv(paths["calculation"]).empty
        assert pd.read_csv(paths["observations"])["n_censored"].sum() == 2
    else:
        assert summary["quantile"] is None
        assert summary["df"] == 0


@pytest.mark.parametrize("conflict", ["out", "figures"])
def test_existing_output_is_untouched(tmp_path, conflict):
    """Конфликт любого из двух каталогов не изменяет ни один прежний файл."""
    existing = tmp_path / conflict / "same"
    existing.mkdir(parents=True)
    sentinel = existing / "keep.txt"
    sentinel.write_text("Не изменять", encoding="utf-8")
    result = analyze_csv("data/manual.csv")
    with pytest.raises(FileExistsError, match="перезапись запрещена"):
        save_analysis(result, "same", tmp_path / "out", tmp_path / "figures")
    assert sentinel.read_text(encoding="utf-8") == "Не изменять"
    other = "figures" if conflict == "out" else "out"
    assert not (tmp_path / other / "same").exists()


def test_failed_save_cleans_only_new_directories(tmp_path, monkeypatch):
    """Ошибка рендера убирает частичный запуск, но не затрагивает соседние файлы."""
    previous = tmp_path / "out" / "previous"
    previous.mkdir(parents=True)
    sentinel = previous / "keep.txt"
    sentinel.write_text("Не изменять", encoding="utf-8")

    def fail_plot(*args, **kwargs):
        """Имитировать отказ построения после записи таблицы и сводки."""
        raise OSError("Ошибка построения")

    monkeypatch.setattr("src.analysis.survival_figure", fail_plot)
    with pytest.raises(OSError, match="построения"):
        save_analysis(analyze_csv("data/manual.csv"), "new", tmp_path / "out", tmp_path / "figures")
    assert not (tmp_path / "out" / "new").exists()
    assert not (tmp_path / "figures" / "new").exists()
    assert sentinel.read_text(encoding="utf-8") == "Не изменять"


@pytest.mark.parametrize("run_name", ["", "../bad", "a/b", ".", "..", "bad name", "-bad", "CON", "lpt1"])
def test_invalid_run_name(tmp_path, run_name):
    """Имя запуска не может менять путь, быть пустым или зарезервированным Windows."""
    with pytest.raises(ValueError, match="[Ии]мя запуска"):
        save_analysis(analyze_csv("data/manual.csv"), run_name, tmp_path / "out", tmp_path / "figures")
    assert not (tmp_path / "out").exists()


def test_same_output_directories_rejected(tmp_path):
    """Таблицы и графики не должны конкурировать за один каталог запуска."""
    with pytest.raises(ValueError, match="раздельными"):
        save_analysis(analyze_csv("data/manual.csv"), "same", tmp_path, tmp_path)
    assert not (tmp_path / "same").exists()


@pytest.mark.parametrize("level", [0, 1, -1, np.nan, np.inf, True, "0.95"])
def test_invalid_confidence(level):
    """Проверить уровень доверия на границе программного API."""
    with pytest.raises(ValueError, match="вероятность"):
        analyze_csv("data/manual.csv", confidence_level=level)


@pytest.mark.parametrize("keyword", ["title", "time_unit"])
def test_empty_labels(keyword):
    """Не допускать пустые подписи в полном анализе."""
    with pytest.raises(ValueError):
        analyze_csv("data/manual.csv", **{keyword: " "})


@pytest.mark.parametrize("options", [
    ["--confidence-level", "nan"], ["--confidence-level", "1"],
    ["--method", "unknown"], ["--tau", "6"], ["--tau", "nan"],
])
def test_cli_bad_parameters_without_files(tmp_path, capsys, options):
    """Ошибочные параметры дают код 2 и не создают каталогов результатов."""
    code = main(["data/manual.csv", *options, "--output-dir", str(tmp_path / "out"), "--figures-dir", str(tmp_path / "figures")])
    assert code == 2
    assert "Ошибка:" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "figures").exists()


@pytest.mark.parametrize("content", [None, "time,censored\n-1,0\n"])
def test_cli_bad_file(tmp_path, capsys, content):
    """Отсутствующий и некорректный CSV отклоняются без traceback и файлов результата."""
    source = tmp_path / "invalid.csv"
    if content is not None:
        source.write_text(content, encoding="utf-8")
    assert main([str(source), "--output-dir", str(tmp_path / "out"), "--figures-dir", str(tmp_path / "figures")]) == 2
    assert "Ошибка:" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_default_run_name():
    """Получить переносимое имя из имени CSV с пробелами и точками."""
    assert default_run_name(Path("данные опыта.v1.csv")) == "данные_опыта_v1"
    assert default_run_name(Path("---.csv")) == "analysis"
