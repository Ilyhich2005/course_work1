"""Проверки медианы и интеграла ступенчатой функции выживания."""

import numpy as np
import pytest

from src.characteristics import median_survival, reliability_summary, restricted_mean_survival_time
from src.kaplan_meier import kaplan_meier_estimator


ATOL = 1e-12


@pytest.fixture
def manual_estimate():
    """Вернуть контрольный пример из TASKS.md."""
    return kaplan_meier_estimator([1, 2, 3, 4, 5], [0, 0, 1, 0, 0])


def test_manual_summary(manual_estimate):
    """Ручной расчёт: медиана 4, площадь 1+0.8+2*0.6+0.3=3.3."""
    result = reliability_summary(manual_estimate)
    assert result.median == 4
    assert result.median_status == "Определяется"
    assert result.tau == 5
    assert result.rmst == pytest.approx(3.3, abs=ATOL, rel=0)


@pytest.mark.parametrize("tau,expected", [(0.5, 0.5), (1, 1), (1.5, 1.4), (2, 1.8), (3, 2.4), (4, 3), (4.5, 3.15), (5, 3.3)])
def test_rmst_partial_intervals(manual_estimate, tau, expected):
    """Интегрировать до первого скачка, в момент скачка и между скачками."""
    assert restricted_mean_survival_time(manual_estimate, tau) == pytest.approx(expected, abs=ATOL, rel=0)
    assert reliability_summary(manual_estimate, tau).tau == tau


def test_exact_half_and_no_interpolation():
    """Точное S=0.5 считается пересечением; медиана не интерполируется."""
    estimate = kaplan_meier_estimator([2, 10], [0, 0])
    assert median_survival(estimate) == 2
    estimate = kaplan_meier_estimator([1, 8, 10], [0, 0, 0])
    assert median_survival(estimate) == 8


def test_undetermined_median_and_censoring_tail():
    """Ненулевая хвостовая оценка сохраняется до последнего цензурирования."""
    estimate = kaplan_meier_estimator([1, 3, 7], [0, 1, 1])
    result = reliability_summary(estimate)
    assert result.median is None
    assert "Не определяется" in result.median_status
    assert result.tau == 7
    assert result.rmst == pytest.approx(5, abs=ATOL, rel=0)
    assert restricted_mean_survival_time(estimate, 4) == pytest.approx(3, abs=ATOL, rel=0)


def test_all_censored():
    """Если отказов нет, RMST(tau)=tau, медиана недоступна."""
    estimate = kaplan_meier_estimator([2, 3, 6], [1, 1, 1])
    assert median_survival(estimate) is None
    assert restricted_mean_survival_time(estimate) == 6
    assert restricted_mean_survival_time(estimate, 4) == 4


@pytest.mark.parametrize("flag,median", [(0, 2.0), (1, None)])
def test_single_object(flag, median):
    """До конца единственного наблюдения S=1, независимо от статуса на конце."""
    estimate = kaplan_meier_estimator([2], [flag])
    assert median_survival(estimate) == median
    assert restricted_mean_survival_time(estimate) == 2


def test_rmst_full_sample_equals_mean():
    """Для полной выборки интеграл до максимума равен выборочному среднему."""
    times = np.array([1, 2, 2, 5, 7])
    estimate = kaplan_meier_estimator(times, [0] * 5)
    assert restricted_mean_survival_time(estimate) == pytest.approx(np.mean(times), abs=ATOL, rel=0)


@pytest.mark.parametrize("tau", [0, -1, 6, np.nan, np.inf, -np.inf, True, "3", [3], 1 + 2j])
def test_invalid_horizon(manual_estimate, tau):
    """Отклонить нечисловой горизонт и экстраполяцию за пределы наблюдений."""
    with pytest.raises(ValueError, match="tau"):
        restricted_mean_survival_time(manual_estimate, tau)
    with pytest.raises(ValueError, match="tau"):
        reliability_summary(manual_estimate, tau)
