"""Ручные и граничные проверки оценки Каплана–Мейера."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from src.data import load_csv
from src.kaplan_meier import kaplan_meier_estimator


ATOL = 1e-12


def test_manual_example():
    """Воспроизвести все столбцы контрольного примера TASKS.md."""
    result = kaplan_meier_estimator([1, 2, 3, 4, 5], [0, 0, 1, 0, 0])
    assert_array_equal(result.failure_times, [1, 2, 4, 5])
    assert_array_equal(result.n_risk, [5, 4, 2, 1])
    assert_array_equal(result.n_failures, [1, 1, 1, 1])
    assert_allclose(result.survival, [0.8, 0.6, 0.3, 0], atol=ATOL, rtol=0)
    assert_allclose(result.distribution, [0.2, 0.4, 0.7, 1], atol=ATOL, rtol=0)
    curve_times, curve_survival = result.step_curve()
    assert_array_equal(curve_times, [0, 1, 2, 4, 5])
    assert_allclose(curve_survival, [1, 0.8, 0.6, 0.3, 0], atol=ATOL, rtol=0)


def test_no_censoring_matches_empirical_distribution():
    """Без цензурирования S(t) равна доле наблюдений строго больше t."""
    times = np.array([4, 2, 1, 2, 6, 4])
    result = kaplan_meier_estimator(times, np.zeros(times.size))
    expected = [np.count_nonzero(times > time) / times.size for time in result.failure_times]
    assert_allclose(result.survival, expected, atol=ATOL, rtol=0)
    assert_array_equal(result.n_failures, [1, 2, 2, 1])


def test_tied_failures_and_censoring():
    """Цензурирование в момент отказа входит в число под риском."""
    result = kaplan_meier_estimator([2, 1, 2, 4, 2], [1, 1, 0, 0, 0])
    assert_array_equal(result.failure_times, [2, 4])
    assert_array_equal(result.n_risk, [4, 1])
    assert_array_equal(result.n_failures, [2, 1])
    assert_allclose(result.survival, [0.5, 0], atol=ATOL, rtol=0)


def test_all_censored():
    """Без отказов таблица пуста, но S=1 на всём интервале наблюдения."""
    result = kaplan_meier_estimator([3, 1, 5], [1, 1, 1])
    for values in (result.failure_times, result.n_risk, result.n_failures, result.survival, result.distribution):
        assert values.size == 0
    curve_times, curve_survival = result.step_curve()
    assert_array_equal(curve_times, [0, 5])
    assert_array_equal(curve_survival, [1, 1])
    assert_array_equal(result.data.times, [1, 3, 5])


@pytest.mark.parametrize("flag,expected", [(0, 0.0), (1, 1.0)])
def test_single_observation(flag: int, expected: float):
    """Единственный объект допускает и отказ, и цензурирование."""
    with np.errstate(all="raise"):
        result = kaplan_meier_estimator([2], [flag])
    curve_times, curve_survival = result.step_curve()
    assert_array_equal(curve_times, [0, 2])
    assert_array_equal(curve_survival, [1, expected])


def test_censoring_after_last_failure():
    """Горизонт и хвост кривой определяются последним наблюдением."""
    result = kaplan_meier_estimator([1, 3, 7], [0, 1, 1])
    assert_array_equal(result.failure_times, [1])
    assert_array_equal(result.data.censor_flags, [0, 1, 1])
    curve_times, curve_survival = result.step_curve()
    assert_array_equal(curve_times, [0, 1, 7])
    assert_allclose(curve_survival, [1, 2 / 3, 2 / 3], atol=ATOL, rtol=0)


def test_permutation_invariance_and_bounds():
    """Порядок наблюдений не влияет на результат; S не возрастает и лежит в [0,1]."""
    times = np.array([1, 2, 2, 4, 5, 5, 8])
    flags = np.array([1, 0, 1, 0, 0, 1, 1])
    expected = kaplan_meier_estimator(times, flags)
    rng = np.random.default_rng(42)
    for _ in range(20):
        order = rng.permutation(times.size)
        result = kaplan_meier_estimator(times[order], flags[order])
        assert_array_equal(result.n_risk, expected.n_risk)
        assert_array_equal(result.n_failures, expected.n_failures)
        assert_array_equal(result.failure_times, expected.failure_times)
        assert_allclose(result.survival, expected.survival, atol=ATOL, rtol=0)
        assert np.all(np.diff(result.survival) <= 0)
        assert np.all((result.survival >= 0) & (result.survival <= 1))


def test_estimator_validates_inputs():
    """Прямой вызов оценивателя не обходит общую валидацию."""
    with pytest.raises(ValueError, match="Статусы"):
        kaplan_meier_estimator([1], [0.5])


def test_manual_csv_pipeline():
    """Загрузить демонстрационный CSV и передать наблюдения в расчёт."""
    data = load_csv("data/manual.csv")
    result = kaplan_meier_estimator(data.times, data.censor_flags)
    assert_allclose(result.survival, [0.8, 0.6, 0.3, 0], atol=ATOL, rtol=0)
