"""Ручные, структурные и граничные проверки актуарной таблицы жизни.

Формула сверена с KM58 §4.1, с. 472, (4b). Ожидания ниже — наши
ручные примеры, не опубликованная независимая числовая таблица.
"""

from dataclasses import FrozenInstanceError
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from src.data import load_csv
from src.kaplan_meier import kaplan_meier_estimator
from src.life_table import actuarial_life_table


ATOL = 1e-12
ARRAY_FIELDS = (
    "edges", "n_risk", "n_events", "n_censored", "effective_risk",
    "conditional_survival", "survival",
)
COLUMNS = [
    "left", "right", "n_risk", "n_events", "n_censored", "effective_risk",
    "conditional_survival", "survival",
]


def test_manual_two_intervals():
    """Воспроизвести фактор 5/9 и терминальный ноль ручного примера."""
    result = actuarial_life_table([1, 2, 3, 4, 5], [0, 0, 1, 0, 0], edges=[0, 3, 5])
    assert_array_equal(result.edges, [0, 3, 5])
    assert_array_equal(result.n_risk, [5, 2])
    assert_array_equal(result.n_events, [2, 2])
    assert_array_equal(result.n_censored, [1, 0])
    assert_allclose(result.effective_risk, [4.5, 2], atol=ATOL, rtol=0)
    assert_allclose(result.conditional_survival, [5 / 9, 0], atol=ATOL, rtol=0)
    assert_allclose(result.survival, [5 / 9, 0], atol=ATOL, rtol=0)
    km = kaplan_meier_estimator(result.data.times, result.data.censor_flags)
    assert_allclose(km.survival[1], 3 / 5, atol=ATOL, rtol=0)
    assert result.survival[0] < km.survival[1]


def test_separating_events_and_losses_matches_km_at_nodes():
    """Разделение интервалов событий и потерь устраняет ошибку группировки."""
    times, flags = [1, 2, 3, 4, 5], [0, 0, 1, 0, 0]
    result = actuarial_life_table(times, flags, edges=[0, 2, 3, 5])
    assert_array_equal(result.n_risk, [5, 3, 2])
    assert_array_equal(result.n_events, [2, 0, 2])
    assert_array_equal(result.n_censored, [0, 1, 0])
    assert_allclose(result.survival, [3 / 5, 3 / 5, 0], atol=ATOL, rtol=0)
    km = kaplan_meier_estimator(times, flags)
    indices = np.searchsorted(km.failure_times, result.edges[1:], side="right") - 1
    assert_allclose(result.survival, km.survival[indices], atol=ATOL, rtol=0)


def test_boundary_events_and_losses_belong_to_left_interval():
    """Точка на правой границе включена ровно один раз, включая ties."""
    result = actuarial_life_table(
        [1, 1, 2, 2, 3, 3], [0, 1, 0, 1, 0, 1], edges=[0, 1, 2, 3]
    )
    assert_array_equal(result.n_risk, [6, 4, 2])
    assert_array_equal(result.n_events, [1, 1, 1])
    assert_array_equal(result.n_censored, [1, 1, 1])
    assert_allclose(result.effective_risk, [11 / 2, 7 / 2, 3 / 2], atol=ATOL, rtol=0)
    assert_allclose(result.conditional_survival, [9 / 11, 5 / 7, 1 / 3], atol=ATOL, rtol=0)
    assert_allclose(result.survival, [9 / 11, 45 / 77, 15 / 77], atol=ATOL, rtol=0)
    # Даже все уникальные времена как границы не разделяют одновременные D/C.
    km = kaplan_meier_estimator(result.data.times, result.data.censor_flags)
    assert not np.allclose(result.survival, km.survival, atol=ATOL, rtol=0)


def test_empty_intervals_and_unequal_widths():
    """Интервалы без наблюдений сохраняются с N и неизменной S."""
    result = actuarial_life_table([2, 6], [0, 1], edges=[0, 1, 2, 5.5, 6])
    assert_array_equal(result.n_risk, [2, 2, 1, 1])
    assert_array_equal(result.n_events, [0, 1, 0, 0])
    assert_array_equal(result.n_censored, [0, 0, 0, 1])
    assert_allclose(result.effective_risk, [2, 2, 1, .5], atol=ATOL, rtol=0)
    assert_allclose(result.conditional_survival, [1, .5, 1, 1], atol=ATOL, rtol=0)
    assert_allclose(result.survival, [1, .5, .5, .5], atol=ATOL, rtol=0)
    assert len(result.to_frame()) == 4


def test_all_censored():
    """Последний интервал всех потерь имеет N_eff=N/2, не деление на ноль."""
    with np.errstate(all="raise"):
        result = actuarial_life_table([1, 2, 3], [1, 1, 1], edges=[0, 1, 1.5, 3])
    assert_array_equal(result.n_risk, [3, 2, 2])
    assert_array_equal(result.n_events, [0, 0, 0])
    assert_array_equal(result.n_censored, [1, 0, 2])
    assert_allclose(result.effective_risk, [2.5, 2, 1], atol=ATOL, rtol=0)
    assert_array_equal(result.conditional_survival, [1, 1, 1])
    assert_array_equal(result.survival, [1, 1, 1])


def test_no_censoring_matches_empirical_survival_at_nodes():
    """Без потерь интервальные произведения телескопируются в эмпирическую S."""
    times = np.array([1, 2, 2, 4, 6, 6])
    result = actuarial_life_table(times, np.zeros(times.size), edges=[0, 2, 3, 6])
    assert_array_equal(result.n_risk, [6, 3, 3])
    assert_array_equal(result.n_events, [3, 0, 3])
    assert_array_equal(result.n_censored, [0, 0, 0])
    expected = [np.count_nonzero(times > right) / times.size for right in result.edges[1:]]
    assert_allclose(result.survival, expected, atol=ATOL, rtol=0)
    assert result.survival[-1] == 0


@pytest.mark.parametrize("flag,expected", [(0, 0.0), (1, 1.0)])
def test_single_observation(flag: int, expected: float):
    """Один объект допускается с пустыми начальными интервалами и обоими статусами."""
    with np.errstate(all="raise"):
        result = actuarial_life_table([2], [flag], edges=[0, 1, 2])
    assert_array_equal(result.n_risk, [1, 1])
    assert_array_equal(result.survival, [1, expected])
    assert result.effective_risk[-1] == 1 - flag / 2


def test_mixed_terminal_interval_does_not_force_km_zero():
    """Смешанный интервал может оставить положительную LT при терминальном KM=0."""
    result = actuarial_life_table([1, 2], [1, 0], edges=[0, 2])
    assert_allclose(result.survival, [1 / 3], atol=ATOL, rtol=0)
    assert kaplan_meier_estimator([1, 2], [1, 0]).survival[-1] == 0


def test_no_hidden_correction_for_censoring_at_end():
    """Половинная поправка применяется явно и в последнем смешанном интервале."""
    times, flags = [1, 3, 3], [0, 1, 1]
    coarse = actuarial_life_table(times, flags, edges=[0, 3])
    separated = actuarial_life_table(times, flags, edges=[0, 2, 3])
    assert_allclose(coarse.effective_risk, [2], atol=ATOL, rtol=0)
    assert_allclose(coarse.survival, [.5], atol=ATOL, rtol=0)
    assert_allclose(separated.survival, [2 / 3, 2 / 3], atol=ATOL, rtol=0)
    assert_allclose(kaplan_meier_estimator(times, flags).survival[-1], 2 / 3, atol=ATOL, rtol=0)


def test_same_counts_different_event_order_bracket_life_table():
    """При фиксированных агрегатах LT лежит между крайними порядками KM (4a)."""
    times = [1, 2, 3, 4, 5]
    early_events = [0, 0, 1, 1, 1]
    late_events = [1, 1, 0, 0, 1]
    early = actuarial_life_table(times, early_events, edges=[0, 4, 5])
    late = actuarial_life_table(times, late_events, edges=[0, 4, 5])
    assert_array_equal(early.n_events, late.n_events)
    assert_array_equal(early.n_censored, late.n_censored)
    assert_array_equal(early.survival, late.survival)
    assert_allclose(early.survival, [.5, .5], atol=ATOL, rtol=0)
    lower = kaplan_meier_estimator(times, late_events).survival[-1]
    upper = kaplan_meier_estimator(times, early_events).survival[-1]
    assert_allclose([lower, upper], [1 / 3, 3 / 5], atol=ATOL, rtol=0)
    assert lower < early.survival[0] < upper


def test_one_interval_matches_exact_fraction_for_all_small_count_combinations():
    """Независимо сверить фактор (4b) дробями для всех малых сочетаний D и C."""
    for n in range(1, 8):
        for n_events in range(n + 1):
            n_censored = n - n_events
            flags = [0] * n_events + [1] * n_censored
            result = actuarial_life_table([2] * n, flags, edges=[0, 2])
            expected = 1 - Fraction(n_events) / (n - Fraction(n_censored, 2))
            assert_allclose(result.survival, [float(expected)], atol=ATOL, rtol=0)


def test_permutation_invariance():
    """Перестановки исходных строк не меняют интервальные массивы."""
    times = np.array([1, 2, 2, 4, 5, 5, 8])
    flags = np.array([1, 0, 1, 0, 0, 1, 1])
    expected = actuarial_life_table(times, flags, edges=[0, 2, 5, 8])
    rng = np.random.default_rng(42)
    for _ in range(20):
        order = rng.permutation(times.size)
        actual = actuarial_life_table(times[order], flags[order], edges=[0, 2, 5, 8])
        for field in ARRAY_FIELDS:
            assert_array_equal(getattr(actual, field), getattr(expected, field))


@pytest.mark.parametrize("dataset", ["genfan", "tongue_diploid"])
@pytest.mark.parametrize("n_intervals", [5, 10])
def test_real_data_balance_and_properties(dataset: str, n_intervals: int):
    """На двух сетках проверить охват реальных данных, не называя их эталоном LT."""
    data = load_csv(f"data/real/{dataset}/observations.csv")
    edges = np.linspace(0, data.observation_end, n_intervals + 1)
    result = actuarial_life_table(data.times, data.censor_flags, edges=edges)
    removed = result.n_events + result.n_censored
    assert result.n_risk[0] == data.n
    assert np.sum(removed) == data.n
    assert np.sum(result.n_events) == np.count_nonzero(data.censor_flags == 0)
    assert np.sum(result.n_censored) == np.count_nonzero(data.censor_flags == 1)
    assert_array_equal(result.n_risk[1:], result.n_risk[:-1] - removed[:-1])
    for index, left in enumerate(edges[:-1]):
        assert result.n_risk[index] == np.count_nonzero(data.times > left)
    assert result.n_risk[-1] - removed[-1] == 0
    assert np.all(result.effective_risk >= result.n_events)
    assert np.all(result.effective_risk > 0)
    assert np.all((result.survival >= 0) & (result.survival <= 1))
    assert np.all(np.diff(result.survival) <= 0)
    assert result.to_frame().shape == (n_intervals, 8)


def test_to_frame_is_a_separate_interval_table():
    """Таблица показывает обе границы и все массивы без влияния на результат."""
    result = actuarial_life_table([1, 2, 3, 4, 5], [0, 0, 1, 0, 0], edges=[0, 3, 5])
    frame = result.to_frame()
    assert list(frame.columns) == COLUMNS
    assert_array_equal(frame["left"], [0, 3])
    assert_array_equal(frame["right"], [3, 5])
    for field in ARRAY_FIELDS[1:]:
        assert_array_equal(frame[field], getattr(result, field))
    assert frame["n_risk"].dtype == np.dtype("int64")
    assert frame["effective_risk"].dtype == np.dtype("float64")
    frame.loc[0, "left"] = 99
    frame.loc[0, "n_events"] = 99
    frame.loc[0, "survival"] = 0
    assert result.edges[0] == 0
    assert result.n_events[0] == 2
    assert result.survival[0] > 0
    assert not hasattr(result, "step_curve")


def test_copies_and_read_only_arrays():
    """Входы и сетка копируются, массивы и поля защищены от обычной записи."""
    times = np.array([3., 1., 2.])
    flags = np.array([0, 0, 1])
    edges = np.array([0., 2., 3.])
    result = actuarial_life_table(times, flags, edges=edges)
    times[:] = 99
    flags[:] = 1
    edges[:] = 99
    assert_array_equal(result.data.times, [1, 2, 3])
    assert_array_equal(result.data.censor_flags, [0, 1, 0])
    assert_array_equal(result.edges, [0, 2, 3])
    for field in ARRAY_FIELDS:
        values = getattr(result, field)
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values[0] = 99
    with pytest.raises(FrozenInstanceError):
        setattr(result, "survival", np.array([0.]))


@pytest.mark.parametrize(
    "edges,message",
    [
        ([], "одномерным"), ([0], "одномерным"), (3, "одномерным"),
        ([[0, 3]], "одномерным"), ([0, np.nan, 3], "конечными"),
        ([0, np.inf, 3], "конечными"), ([0, -np.inf, 3], "конечными"),
        ([1, 3], "Первая"), ([-1, 3], "Первая"),
        ([0, 1, 1, 3], "возрастать"), ([0, 2, 1, 3], "возрастать"),
        ([0, -1, 3], "возрастать"), ([0, 0, 3], "возрастать"),
        ([0, 2], "Последняя"), ([0, 4], "Последняя"),
        ([0, np.nextafter(3., 0.)], "Последняя"),
        ([0, np.nextafter(3., 4.)], "Последняя"),
        ([0, 3 + 1j], "вещественными"), ([0, "ошибка"], "вещественными"),
    ],
)
def test_invalid_edges_are_rejected(edges, message: str):
    """Нельзя терять данные, экстраполировать или молча округлять конец сетки."""
    with pytest.raises(ValueError, match=message):
        actuarial_life_table([1, 2, 3], [0, 1, 0], edges=edges)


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
    """Общая валидация наблюдений не обходится новым оценивателем."""
    with pytest.raises(ValueError):
        actuarial_life_table(times, flags, edges=[0, 3])


def test_extreme_finite_times_do_not_need_interval_width_arithmetic():
    """Подсчёт по границам не требует деления на ширину или масштаб времени."""
    with np.errstate(all="raise"):
        result = actuarial_life_table([1e-200, 1e200], [0, 1], edges=[0, 1, 1e200])
    assert_allclose(result.survival, [.5, .5], atol=ATOL, rtol=0)


def test_manual_csv_pipeline():
    """Проверить путь из ручного проектного CSV в интервальный расчёт."""
    data = load_csv("data/manual.csv")
    result = actuarial_life_table(data.times, data.censor_flags, edges=[0, 3, 5])
    assert_allclose(result.survival, [5 / 9, 0], atol=ATOL, rtol=0)
