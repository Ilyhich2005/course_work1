"""Общий горизонт, узлы LT, график, сохранение, неуспех Weibull и CLI."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from src.comparison import compare_csv, comparison_figure, main, save_comparison


@pytest.fixture
def manual():
    """Вернуть сравнение на проектном ручном примере."""
    return compare_csv("data/manual.csv", edges=[0, 3, 5], time_unit="условные единицы")


def test_manual_nodes(manual):
    """Ручная таблица содержит значения после событий <=t; LT без интерполяции."""
    frame = manual.to_frame()
    np.testing.assert_array_equal(frame.time, [0, 3, 5])
    np.testing.assert_allclose(frame.survival_km, [1, 3/5, 0], atol=1e-14)
    np.testing.assert_allclose(frame.survival_na, np.exp(-np.array([0, 9/20, 39/20])))
    np.testing.assert_allclose(frame.survival_lt, [1, 5/9, 0])
    np.testing.assert_allclose(frame.survival_weibull, manual.weibull.survival_at([0, 3, 5]))
    assert set(frame.weibull_status) == {"ok"}
    frame.loc[0, "survival_lt"] = 99
    assert manual.to_frame().survival_lt[0] == 1


def test_tied_events_at_nodes(tmp_path):
    """На границе учтены события и совпавшая потеря, начальная S=1 не скачок."""
    path = tmp_path / "ties.csv"
    path.write_text("time,censored\n2,0\n2,0\n2,1\n4,1\n", encoding="utf-8")
    result = compare_csv(path, edges=[0, 1, 2, 4])
    frame = result.to_frame()
    np.testing.assert_allclose(frame.survival_km, [1, 1, .5, .5])
    np.testing.assert_allclose(frame.survival_na, [1, 1, np.exp(-.5), np.exp(-.5)])
    np.testing.assert_allclose(frame.survival_lt, [1, 1, 3/7, 3/7])
    for estimate in [result.km, result.na, result.lt, result.weibull]:
        np.testing.assert_array_equal(estimate.data.times, [2, 2, 2, 4])
        np.testing.assert_array_equal(estimate.data.censor_flags, [0, 0, 1, 1])


@pytest.mark.parametrize("content,edges,status", [
    ("1,1\n2,1\n", [0, 1, 2], "no_events"),
    ("1,0\n", [0, 1], "no_finite_mle"),
])
def test_undefined_weibull_is_not_dropped(tmp_path, content, edges, status):
    """Недоступный метод сохраняет колонку/статус, но не рисуется как кривая."""
    path = tmp_path / "data.csv"
    path.write_text("time,censored\n" + content, encoding="utf-8")
    result = compare_csv(path, edges=edges)
    frame = result.to_frame()
    assert result.weibull.status == status
    assert frame.survival_weibull.isna().all()
    assert set(frame.weibull_status) == {status}
    assert any(status in note for note in result.warnings)
    figure = comparison_figure(result)
    assert "weibull" not in {line.get_gid() for line in figure.axes[0].lines}
    paths = save_comparison(result, "failed-fit", tmp_path / "out", tmp_path / "fig")
    summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert summary["weibull"]["shape"] is None
    assert summary["weibull"]["status"] == status
    assert pd.read_csv(paths["table"]).survival_weibull.isna().all()
    assert pd.read_csv(paths["table"]).survival_km.notna().all()
    figure.clear()


def test_numerical_failure_continues():
    """Бюджет Weibull не прерывает остальные три расчёта."""
    result = compare_csv("data/manual.csv", edges=[0, 3, 5], max_iter=1)
    assert result.weibull.status == "numerical_failure"
    assert result.to_frame().survival_weibull.isna().all()
    assert result.to_frame().survival_km.notna().all()


def test_figure_topology_and_horizon(manual):
    """LT — только маркеры, KM/NA — post-ступени; все кривые до tau, без ДИ."""
    figure = comparison_figure(manual)
    axes = figure.axes[0]
    lines = {line.get_gid(): line for line in axes.lines}
    assert lines["lt_nodes"].get_linestyle() == "None"
    assert lines["lt_nodes"].get_marker() == "o"
    np.testing.assert_array_equal(lines["lt_nodes"].get_xdata(), [0, 3, 5])
    for key in ["km", "na"]:
        assert lines[key].get_drawstyle() == "steps-post"
        assert 4 in lines[key].get_xdata()  # Точное событие не заменено сеткой LT.
    for line in lines.values():
        assert np.all(line.get_xdata() >= 0)
        assert np.all(line.get_xdata() <= 5)
    np.testing.assert_allclose(axes.get_xlim(), [0, 5])
    assert not axes.collections  # Нет полос ДИ или иной заливки.
    assert "условные единицы" in axes.get_xlabel()
    figure.clear()


def test_metadata_and_hash(manual):
    """Сводка сохраняет единицы, горизонт, сетку, происхождение и ограничения."""
    summary = manual.summary()
    assert summary["input_sha256"] == hashlib.sha256(Path("data/manual.csv").read_bytes()).hexdigest()
    assert summary["edges"] == [0, 3, 5]
    assert summary["horizon"] == 5
    assert summary["n_events"] == 4 and summary["n_censored"] == 1
    assert "П2" in summary["sources"]["weibull"]
    assert "интерполяция" in " ".join(summary["warnings"])
    assert "ДИ" in manual.summary_text()
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("dataset,unit", [("genfan", "часы"), ("tongue_diploid", "недели")])
@pytest.mark.parametrize("intervals", [5, 10])
def test_real_data_separate_comparisons(dataset, unit, intervals):
    """Сравнения не объединяют объекты/единицы и сохраняют рабочие сетки."""
    from src.data import load_csv
    path = Path(f"data/real/{dataset}/observations.csv")
    data = load_csv(path)
    edges = np.linspace(0, data.observation_end, intervals + 1)
    result = compare_csv(path, edges=edges, time_unit=unit)
    assert result.weibull.status == "ok"
    assert result.to_frame().shape[0] == intervals + 1
    assert result.summary()["time_unit"] == unit
    assert result.summary()["horizon"] == data.observation_end
    assert result.km.data.n == data.n
    assert np.all(result.to_frame().survival_na >= result.to_frame().survival_km - 1e-14)


def test_export_files(manual, tmp_path):
    """Сохраняются сводная/детальные таблицы, сводки и PNG без изменения схем старого CLI."""
    paths = save_comparison(manual, "test", tmp_path / "out", tmp_path / "figures")
    assert len(paths) == 7
    assert all(path.is_file() for path in paths.values())
    assert paths["figure"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert paths["table"].read_bytes().startswith(b"\xef\xbb\xbf")
    pd.testing.assert_frame_equal(pd.read_csv(paths["table"]), manual.to_frame(), check_dtype=False)
    assert len(pd.read_csv(paths["life_table"])) == 2
    assert len(pd.read_csv(paths["km"])) == 4
    assert len(pd.read_csv(paths["na"])) == 4
    summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert summary["implementation_sha256"]["comparison.py"] == hashlib.sha256(Path("src/comparison.py").read_bytes()).hexdigest()


@pytest.mark.parametrize("conflict", ["out", "figures"])
def test_conflict_does_not_change_existing(manual, tmp_path, conflict):
    """Конфликт любого из путей проверяется до записи первого файла."""
    existing = tmp_path / conflict / "test"
    existing.mkdir(parents=True)
    marker = existing / "marker"
    marker.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        save_comparison(manual, "test", tmp_path / "out", tmp_path / "figures")
    assert marker.read_bytes() == b"original"
    other = "figures" if conflict == "out" else "out"
    assert not (tmp_path / other / "test").exists()


def test_rollback_on_plot_error(manual, tmp_path, monkeypatch):
    """При ошибке записи удаляются только новые каталоги этого вызова."""
    def fail_save(*args, **kwargs):
        """Имитировать ошибку диска при сохранении PNG."""
        raise OSError("Тестовая ошибка записи")

    monkeypatch.setattr(Figure, "savefig", fail_save)
    with pytest.raises(OSError):
        save_comparison(manual, "test", tmp_path / "out", tmp_path / "figures")
    assert not (tmp_path / "out" / "test").exists()
    assert not (tmp_path / "figures" / "test").exists()


@pytest.mark.parametrize("name", ["../bad", "", "bad/name", "CON", "nul", "LPT1"])
def test_invalid_run_names(manual, tmp_path, name):
    """Опасные/непереносимые имена отклоняются до создания файлов."""
    with pytest.raises(ValueError):
        save_comparison(manual, name, tmp_path / "out", tmp_path / "fig")


@pytest.mark.parametrize("nested", [False, True])
def test_overlapping_paths(manual, tmp_path, nested):
    """Одинаковые и вложенные каталоги не смешивают таблицы и графики."""
    figures = tmp_path / "test" if nested else tmp_path
    with pytest.raises(ValueError):
        save_comparison(manual, "test", tmp_path, figures)


@pytest.mark.parametrize("options", [{"edges": [0, 6]}, {"edges": [0, 3, 3, 5]},
                                       {"edges": [1, 5]}, {"edges": [0, 5], "title": ""},
                                       {"edges": [0, 5], "time_unit": None},
                                       {"edges": [0, 5], "grid_note": " "}])
def test_invalid_parameters(options):
    """Невалидная сетка/подписи не приводят к частичному результату."""
    with pytest.raises(ValueError):
        compare_csv("data/manual.csv", **options)


def test_cli_module(tmp_path):
    """Реальный python -m создаёт сравнение с явно сохранённой равномерной сеткой."""
    args = [sys.executable, "-m", "src.comparison", "data/manual.csv", "--intervals", "5",
            "--run-name", "cli", "--output-dir", str(tmp_path / "out"),
            "--figures-dir", str(tmp_path / "fig")]
    process = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", check=False)
    assert process.returncode == 0, process.stderr
    summary = json.loads((tmp_path / "out/cli/summary.json").read_text(encoding="utf-8"))
    assert summary["edges"] == [0, 1, 2, 3, 4, 5]
    assert "не окончательная" in summary["grid_note"]
    repeated = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", check=False)
    assert repeated.returncode == 2
    assert "Перезапись запрещена" in repeated.stderr


def test_cli_explicit_edges(tmp_path, capsys):
    """Отдельный CLI также принимает явные неравномерные границы."""
    code = main(["data/manual.csv", "--edges", "0", "3", "5", "--run-name", "edges",
                 "--output-dir", str(tmp_path / "out"), "--figures-dir", str(tmp_path / "fig")])
    assert code == 0
    assert "Файл" in capsys.readouterr().out
    assert json.loads((tmp_path / "out/edges/summary.json").read_text(encoding="utf-8"))["edges"] == [0, 3, 5]


@pytest.mark.parametrize("args", [["--intervals", "0"], ["--edges", "0", "6"]])
def test_cli_validation_errors(args, tmp_path, capsys):
    """Ошибка входа возвращает код 2 и не создаёт каталоги запуска."""
    code = main(["data/manual.csv", *args, "--run-name", "bad",
                 "--output-dir", str(tmp_path / "out"), "--figures-dir", str(tmp_path / "fig")])
    assert code == 2 and "Ошибка" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
