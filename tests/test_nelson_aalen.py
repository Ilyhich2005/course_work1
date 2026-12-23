"""Ручной, литературный и граничный контроль собственной оценки NA."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from src.data import load_csv
from src.kaplan_meier import kaplan_meier_estimator
from src.nelson_aalen import nelson_aalen_estimator


ATOL = 1e-12
ARRAY_FIELDS = (
    "failure_times", "n_risk", "n_failures", "hazard_increments", "cumulative_hazard", "survival"
)
COLUMNS = ["time", "n_risk", "n_failures", "hazard_increment", "cumulative_hazard", "survival"]


def test_manual_example():
    """Проверить каждое приращение и точные ручные накопленные дроби."""
    result = nelson_aalen_estimator([1, 2, 3, 4, 5], [0, 0, 1, 0, 0])
    expected_hazard = [1 / 5, 9 / 20, 19 / 20, 39 / 20]
    assert_array_equal(result.failure_times, [1, 2, 4, 5])
    assert_array_equal(result.n_risk, [5, 4, 2, 1])
    assert_array_equal(result.n_failures, [1, 1, 1, 1])
    assert_allclose(result.hazard_increments, [1 / 5, 1 / 4, 1 / 2, 1], atol=ATOL, rtol=0)
    assert_allclose(result.cumulative_hazard, expected_hazard, atol=ATOL, rtol=0)
    assert_allclose(result.survival, np.exp(-np.array(expected_hazard)), atol=ATOL, rtol=0)
    curve_times, curve_survival = result.step_curve()
    assert_array_equal(curve_times, [0, 1, 2, 4, 5])
    assert_allclose(curve_survival, np.exp(-np.array([0, *expected_hazard])), atol=ATOL, rtol=0)


def test_nist_literature_example():
    """Сверить точные дроби и отдельно неточную опубликованную колонку NIST.

    NIST/SEMATECH §8.2.2.2, блок Example, nist-apr222.html:
    в источнике 1=событие, здесь каждый статус обращён в проектный.
    Числа .924/1.424 не являются округлением точных .925/1.425.
    Допуск 0.0011 относится только к колонке источника, не к алгоритму.
    Пример учебный, его не выдаём за выбранные реальные данные.
    """
    times = [37, 50, 73, 100, 132, 195, 200, 222, 248, 250]
    source_event_flags = np.array([1, 0, 1, 0, 1, 1, 0, 1, 1, 0])
    result = nelson_aalen_estimator(times, 1 - source_event_flags)
    assert_array_equal(result.failure_times, [37, 73, 132, 195, 222, 248])
    assert_array_equal(result.n_risk, [10, 8, 6, 5, 3, 2])
    assert_array_equal(result.n_failures, [1, 1, 1, 1, 1, 1])
    exact_hazard = [1 / 10, 9 / 40, 47 / 120, 71 / 120, 37 / 40, 57 / 40]
    assert_allclose(result.hazard_increments, [1 / 10, 1 / 8, 1 / 6, 1 / 5, 1 / 3, 1 / 2],
                    atol=ATOL, rtol=0)
    assert_allclose(result.cumulative_hazard, exact_hazard, atol=ATOL, rtol=0)
    assert_allclose(result.cumulative_hazard, [.10, .225, .391, .591, .924, 1.424],
                    atol=0.0011, rtol=0)
    # В NIST exp(−H) не опубликована: здесь контроль производного расчёта.
    assert_allclose(result.survival, np.exp(-np.array(exact_hazard)), atol=ATOL, rtol=0)
    curve_times, curve_survival = result.step_curve()
    assert_array_equal(curve_times, [0, 37, 73, 132, 195, 222, 248, 250])
    assert_allclose(curve_survival[-2:], [np.exp(-57 / 40)] * 2, atol=ATOL, rtol=0)


def test_ties_use_one_unadjusted_increment():
    """Два события и потеря при t=2 дают 2/4, а не 1/4+1/3."""
    result = nelson_aalen_estimator([2, 2, 2, 4], [0, 0, 1, 0])
    assert_array_equal(result.failure_times, [2, 4])
    assert_array_equal(result.n_risk, [4, 1])
    assert_array_equal(result.n_failures, [2, 1])
    assert_allclose(result.hazard_increments, [1 / 2, 1], atol=ATOL, rtol=0)
    assert_allclose(result.cumulative_hazard, [1 / 2, 3 / 2], atol=ATOL, rtol=0)
    assert_allclose(result.survival, np.exp(-np.array([.5, 1.5])), atol=ATOL, rtol=0)


def test_censoring_before_and_at_event():
    """Потеря до события исключена, потеря одновременно с ним включена в риск."""
    result = nelson_aalen_estimator([1, 2, 2, 4, 2], [1, 1, 0, 0, 0])
    assert_array_equal(result.n_risk, [4, 1])
    assert_allclose(result.cumulative_hazard, [1 / 2, 3 / 2], atol=ATOL, rtol=0)


def test_all_censored():
    """Без событий нет строк таблицы; на наблюдаемом интервале S=1."""
    with np.errstate(all="raise"):
        result = nelson_aalen_estimator([3, 1, 5], [1, 1, 1])
    for field in ARRAY_FIELDS:
        assert getattr(result, field).size == 0
    frame = result.to_frame()
    assert frame.empty
    assert list(frame.columns) == COLUMNS
    assert frame["n_risk"].dtype == np.dtype("int64")
    assert frame["cumulative_hazard"].dtype == np.dtype("float64")
    curve_times, curve_survival = result.step_curve()
    assert_array_equal(curve_times, [0, 5])
    assert_array_equal(curve_survival, [1, 1])


@pytest.mark.parametrize("flag,expected", [(0, np.exp(-1)), (1, 1.0)])
def test_single_observation(flag: int, expected: float):
    """Один отказ даёт e^(−1), а не терминальный ноль KM."""
    with np.errstate(all="raise"):
        result = nelson_aalen_estimator([2], [flag])
    curve_times, curve_survival = result.step_curve()
    assert_array_equal(curve_times, [0, 2])
    assert_allclose(curve_survival, [1, expected], atol=ATOL, rtol=0)
    assert result.failure_times.size == 1 - flag


def test_all_fail_at_same_time():
    """Совместный терминальный отказ всей группы даёт H=1 и S=e^(−1)."""
    with np.errstate(all="raise"):
        result = nelson_aalen_estimator([2, 2, 2], [0, 0, 0])
    assert_array_equal(result.n_risk, [3])
    assert_array_equal(result.n_failures, [3])
    assert_array_equal(result.hazard_increments, [1])
    assert_allclose(result.survival, [np.exp(-1)], atol=ATOL, rtol=0)


def test_no_censoring_is_not_empirical_survival():
    """Даже без потерь NA не подменяется дополнением эмпирической функции."""
    times = np.array([4, 2, 1, 2, 6, 4])
    result = nelson_aalen_estimator(times, np.zeros(times.size))
    assert_array_equal(result.n_failures, [1, 2, 2, 1])
    expected_hazard = [1 / 6, 17 / 30, 37 / 30, 67 / 30]
    assert_allclose(result.cumulative_hazard, expected_hazard, atol=ATOL, rtol=0)
    empirical = np.array([np.count_nonzero(times > time) / times.size for time in result.failure_times])
    assert np.all(result.survival > empirical)
    assert empirical[-1] == 0
    assert result.survival[-1] > 0


def test_censoring_after_last_failure():
    """Хвост кривой заканчивается последним наблюдением, не последним событием."""
    result = nelson_aalen_estimator([1, 3, 7], [0, 1, 1])
    assert_array_equal(result.failure_times, [1])
    assert_allclose(result.cumulative_hazard, [1 / 3], atol=ATOL, rtol=0)
    curve_times, curve_survival = result.step_curve()
    assert_array_equal(curve_times, [0, 1, 7])
    assert_allclose(curve_survival, [1, np.exp(-1 / 3), np.exp(-1 / 3)], atol=ATOL, rtol=0)


def test_permutation_invariance_and_properties():
    """Перестановки, включая порядок совпадений, не меняют оценку и её свойства."""
    times = np.array([1, 2, 2, 2, 4, 5, 5, 8])
    flags = np.array([1, 0, 1, 0, 0, 0, 1, 1])
    expected = nelson_aalen_estimator(times, flags)
    km = kaplan_meier_estimator(times, flags)
    rng = np.random.default_rng(42)
    for _ in range(20):
        order = rng.permutation(times.size)
        result = nelson_aalen_estimator(times[order], flags[order])
        for field in ARRAY_FIELDS:
            assert_array_equal(getattr(result, field), getattr(expected, field))
        assert np.all(np.diff(result.cumulative_hazard) >= 0)
        assert np.all(np.diff(result.survival) <= 0)
        assert np.all((result.survival > 0) & (result.survival <= 1))
        assert np.all(result.survival > km.survival)


@pytest.mark.parametrize("dataset", ["genfan", "tongue_diploid"])
def test_selected_real_data_properties(dataset: str):
    """На тех же реальных наблюдениях множества риска NA и KM совпадают.

    Это структурный контроль сравнения, не опубликованный эталон этих данных.
    """
    data = load_csv(f"data/real/{dataset}/observations.csv")
    result = nelson_aalen_estimator(data.times, data.censor_flags)
    km = kaplan_meier_estimator(data.times, data.censor_flags)
    assert_array_equal(result.failure_times, km.failure_times)
    assert_array_equal(result.n_risk, km.n_risk)
    assert_array_equal(result.n_failures, km.n_failures)
    assert np.all(result.survival > km.survival)
    assert np.all(np.diff(result.cumulative_hazard) > 0)
    assert result.step_curve()[0][-1] == data.observation_end


def test_to_frame_is_a_separate_event_table():
    """Таблица не содержит потерь/нуля; её изменение не изменяет результат."""
    result = nelson_aalen_estimator([1, 2, 3], [0, 1, 0])
    frame = result.to_frame()
    assert list(frame.columns) == COLUMNS
    assert_array_equal(frame["time"], [1, 3])
    assert_array_equal(frame["n_risk"], [3, 1])
    assert_array_equal(frame["n_failures"], [1, 1])
    assert_allclose(frame["hazard_increment"], [1 / 3, 1], atol=ATOL, rtol=0)
    assert_allclose(frame["cumulative_hazard"], [1 / 3, 4 / 3], atol=ATOL, rtol=0)
    assert_allclose(frame["survival"], np.exp(-np.array([1 / 3, 4 / 3])), atol=ATOL, rtol=0)
    frame.loc[0, "survival"] = 0
    frame.loc[0, "time"] = 99
    assert result.survival[0] == np.exp(-1 / 3)
    assert result.failure_times[0] == 1


def test_input_copies_and_read_only_arrays():
    """Входы копируются, поля результата и массивы защищены от обычной записи."""
    times = np.array([3., 1., 2.])
    flags = np.array([0, 0, 1])
    result = nelson_aalen_estimator(times, flags)
    times[:] = 99
    flags[:] = 1
    assert_array_equal(result.data.times, [1, 2, 3])
    assert_array_equal(result.data.censor_flags, [0, 1, 0])
    for field in ARRAY_FIELDS:
        values = getattr(result, field)
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values[0] = 99
    with pytest.raises(FrozenInstanceError):
        setattr(result, "survival", np.array([0.]))
    curve_times, curve_survival = result.step_curve()
    curve_times[1] = 99
    curve_survival[1] = 0
    assert result.failure_times[0] == 1
    assert result.survival[0] > 0


@pytest.mark.parametrize(
    "times,flags",
    [
        ([], []), ([1, 2], [0]), ([0], [0]), ([-1], [0]),
        ([np.nan], [0]), ([np.inf], [0]), ([1], [np.nan]),
        ([1], [.5]), ([1], [2]), ([[1]], [[0]]), ([1 + 1j], [0]),
        (["не число"], [0]),
    ],
)
def test_invalid_observations_are_rejected(times, flags):
    """Прямой вызов NA использует общую валидацию без обходных допущений."""
    with pytest.raises(ValueError):
        nelson_aalen_estimator(times, flags)


def test_manual_csv_pipeline():
    """Проверить загрузку проектного CSV и передачу пар в новый оцениватель."""
    data = load_csv("data/manual.csv")
    result = nelson_aalen_estimator(data.times, data.censor_flags)
    assert_allclose(result.cumulative_hazard, [.2, .45, .95, 1.95], atol=ATOL, rtol=0)
