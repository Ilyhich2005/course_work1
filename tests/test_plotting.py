"""Проверки данных графика, маркеров и разрывов недоступных интервалов."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from src.kaplan_meier import kaplan_meier_estimator
from src.plotting import survival_figure
from src.uncertainty import confidence_intervals


ATOL = 1e-12


def test_curve_and_censor_markers():
    """Маркеры совпавшего цензурирования ставятся на S после скачка."""
    estimate = kaplan_meier_estimator([1, 2, 2, 5], [0, 0, 1, 1])
    figure = survival_figure(confidence_intervals(estimate), time_unit="часы")
    axes = figure.axes[0]
    lines = {line.get_gid(): line for line in axes.lines}
    assert_array_equal(lines["survival"].get_xdata(), [0, 1, 2, 5])
    assert_allclose(lines["survival"].get_ydata(), [1, 0.75, 0.5, 0.5], atol=ATOL, rtol=0)
    assert lines["survival"].get_drawstyle() == "steps-post"
    assert_array_equal(lines["censoring"].get_xdata(), [2, 5])
    assert_allclose(lines["censoring"].get_ydata(), [0.5, 0.5], atol=ATOL, rtol=0)
    assert axes.get_xlabel() == "Время (часы)"
    assert axes.get_ylabel() == "Вероятность выживания S(t)"
    assert axes.get_xlim() == pytest.approx((0, 5.2), abs=ATOL, rel=0)
    figure.clear()


def test_censoring_before_first_failure():
    """До первого отказа маркер лежит на начальном уровне S=1."""
    estimate = kaplan_meier_estimator([1, 2, 3], [1, 0, 1])
    figure = survival_figure(confidence_intervals(estimate))
    marker = next(line for line in figure.axes[0].lines if line.get_gid() == "censoring")
    assert_allclose(marker.get_ydata(), [1, 0.5], atol=ATOL, rtol=0)
    figure.clear()


def test_missing_intervals_are_not_connected():
    """Искусственно недоступная внутренняя строка разрывает линии и заливку."""
    estimate = kaplan_meier_estimator([1, 2, 3, 4, 5], [0, 0, 1, 0, 0])
    intervals = confidence_intervals(estimate)
    lower, upper = intervals.lower.copy(), intervals.upper.copy()
    lower[1] = upper[1] = np.nan
    intervals = replace(intervals, lower=lower, upper=upper, status=("ok", "survival_one", "ok", "survival_zero"))
    figure = survival_figure(intervals)
    bounds = [line for line in figure.axes[0].lines if line.get_gid() == "ci_lower"]
    assert len(bounds) == 2
    assert_array_equal(bounds[0].get_xdata(), [1, 2])
    assert_array_equal(bounds[1].get_xdata(), [4, 5])
    assert len(figure.axes[0].collections) == 2
    for collection in figure.axes[0].collections:
        for path in collection.get_paths():
            times = path.vertices[:, 0]
            assert not np.any((times > 2) & (times < 4))
    figure.clear()


def test_terminal_drop_is_inside_axes():
    """Последний скачок в ноль виден внутри области, а не скрыт правой рамкой."""
    estimate = kaplan_meier_estimator([1, 2], [0, 0])
    figure = survival_figure(confidence_intervals(estimate))
    axes = figure.axes[0]
    line = next(line for line in axes.lines if line.get_gid() == "survival")
    assert line.get_xdata()[-1] == 2
    assert line.get_ydata()[-1] == 0
    assert axes.get_xlim()[1] > 2
    assert not np.any(line.get_xdata() > 2)
    figure.clear()


def test_ci_extends_to_observation_end():
    """Хвост ДИ продолжается до последнего цензурирования, не последнего отказа."""
    estimate = kaplan_meier_estimator([1, 3, 7], [0, 1, 1])
    figure = survival_figure(confidence_intervals(estimate))
    line = next(line for line in figure.axes[0].lines if line.get_gid() == "ci_lower")
    assert_array_equal(line.get_xdata(), [1, 7])
    figure.clear()


@pytest.mark.parametrize("times,flags", [([1, 2, 5], [1, 1, 1]), ([2], [0]), ([2], [1])])
def test_boundary_png_without_intervals(tmp_path, times, flags):
    """Отсутствие доступных ДИ не мешает построению PNG и самой кривой."""
    estimate = kaplan_meier_estimator(times, flags)
    figure = survival_figure(confidence_intervals(estimate))
    assert not any(line.get_gid() == "ci_lower" for line in figure.axes[0].lines)
    assert any("доступных интервалов нет" in text.get_text() for text in figure.texts)
    path = tmp_path / "boundary.png"
    figure.savefig(path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    figure.clear()


def test_interval_at_last_observation():
    """Отказ и цензурирование на конце имеют точечный ДИ без горизонтальной длины."""
    estimate = kaplan_meier_estimator([2, 2], [0, 1])
    figure = survival_figure(confidence_intervals(estimate, method="normal"))
    line = next(line for line in figure.axes[0].lines if line.get_gid() == "ci_lower")
    assert_array_equal(line.get_xdata(), [2, 2])
    assert len(figure.axes[0].collections) == 2
    figure.clear()


@pytest.mark.parametrize("keyword", ["time_unit", "title"])
def test_empty_plot_labels(keyword):
    """Пустые единицы времени и заголовок отклоняются до рисования."""
    estimate = kaplan_meier_estimator([1, 2], [0, 1])
    with pytest.raises(ValueError):
        survival_figure(confidence_intervals(estimate), **{keyword: " "})
