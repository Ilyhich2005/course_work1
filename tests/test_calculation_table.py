"""Ручные, литературные и граничные проверки объясняющих таблиц."""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

from src.calculation_table import calculation_table, observation_table
from src.data import load_csv
from src.kaplan_meier import kaplan_meier_estimator
from src.uncertainty import greenwood_variance


ROOT = Path(__file__).resolve().parents[1]
ATOL = 1e-12


def test_manual_factors_and_greenwood_contributions():
    """Развернуть ручной пример, сохранив явную недоступность последнего слагаемого."""
    estimate = kaplan_meier_estimator([1, 2, 3, 4, 5], [0, 0, 1, 0, 0])
    with np.errstate(all="raise"):
        table = calculation_table(estimate)
    assert_array_equal(table["time"], [1, 2, 4, 5])
    assert_array_equal(table["n_risk"], [5, 4, 2, 1])
    assert_array_equal(table["n_censored"], [0, 0, 0, 0])
    assert_allclose(table["conditional_failure"], [1/5, 1/4, 1/2, 1], atol=ATOL, rtol=0)
    assert_allclose(table["survival_factor"], [4/5, 3/4, 1/2, 0], atol=ATOL, rtol=0)
    assert_allclose(table["survival_before"], [1, .8, .6, .3], atol=ATOL, rtol=0)
    assert_allclose(table["survival"], [.8, .6, .3, 0], atol=ATOL, rtol=0)
    assert_allclose(table["greenwood_term"], [1/20, 1/12, 1/2, np.nan], atol=ATOL, rtol=0)
    assert_allclose(table["greenwood_sum"], [1/20, 2/15, 19/30, np.nan], atol=ATOL, rtol=0)
    assert_allclose(table["variance"], [.032, .048, .057, 0], atol=ATOL, rtol=0)
    assert "соглашению" in table["greenwood_status"].iloc[-1]


def test_observation_table_explains_censor_only_time():
    """Снятие объекта в момент 3 уменьшает риск с 3 до 2 без скачка S."""
    estimate = kaplan_meier_estimator([1, 2, 3, 4, 5], [0, 0, 1, 0, 0])
    table = observation_table(estimate)
    assert_array_equal(table["n_risk"], [5, 4, 3, 2, 1])
    assert_array_equal(table["n_after_failures"], [4, 3, 3, 1, 0])
    assert_array_equal(table["n_after_observation"], [4, 3, 2, 1, 0])
    row = table.loc[table["time"] == 3].iloc[0]
    assert row["n_failures"] == 0
    assert row["n_censored"] == 1
    assert row["survival_before"] == pytest.approx(.6, abs=ATOL, rel=0)
    assert row["survival"] == pytest.approx(.6, abs=ATOL, rel=0)


def test_tied_events_precede_censoring():
    """Два события и одно цензурирование при t=2 используют общий риск 4."""
    estimate = kaplan_meier_estimator([2, 2, 2, 4], [0, 0, 1, 1])
    observations = observation_table(estimate)
    table = calculation_table(estimate)
    assert_array_equal(observations["n_risk"], [4, 1])
    assert_array_equal(observations["n_after_failures"], [2, 1])
    assert_array_equal(observations["n_after_observation"], [1, 0])
    assert_array_equal(table["n_censored"], [1])
    assert_allclose(table["conditional_failure"], [.5], atol=ATOL, rtol=0)
    assert_allclose(table["greenwood_term"], [2/(4*2)], atol=ATOL, rtol=0)
    assert_allclose(observations["survival"], [.5, .5], atol=ATOL, rtol=0)


def test_censoring_before_first_event_keeps_initial_one():
    """До первого события обе стороны цензурирования имеют S=1."""
    estimate = kaplan_meier_estimator([1, 2, 3], [1, 0, 1])
    table = observation_table(estimate)
    assert_allclose(table["survival_before"], [1, 1, .5], atol=ATOL, rtol=0)
    assert_allclose(table["survival"], [1, .5, .5], atol=ATOL, rtol=0)
    assert calculation_table(estimate)["n_risk"].iloc[0] == 2


def test_original_article_contributions():
    """Сохранить дроби Table 464 и получить округлённую дисперсию с. 467."""
    estimate = kaplan_meier_estimator([.8, 1, 2.7, 3.1, 5.4, 7, 9.2, 12.1], [0, 1, 1, 0, 0, 1, 0, 1])
    table = calculation_table(estimate)
    assert_array_equal(table["n_risk"], [8, 5, 4, 2])
    assert_allclose(table["survival"], [7/8, 7/10, 21/40, 21/80], atol=ATOL, rtol=0)
    assert_allclose(table["greenwood_term"], [1/56, 1/20, 1/12, 1/2], atol=ATOL, rtol=0)
    assert table["variance"].iloc[2] == pytest.approx(.042, abs=.0005, rel=0)


def test_no_events_has_empty_calculation_and_full_observations():
    """Все цензурированы: таблица событий пуста, а движение риска видно."""
    estimate = kaplan_meier_estimator([1, 2, 2], [1, 1, 1])
    with np.errstate(all="raise"):
        table = calculation_table(estimate)
        observations = observation_table(estimate)
    assert table.empty
    assert "greenwood_term" in table.columns
    assert_array_equal(observations["n_risk"], [3, 2])
    assert_array_equal(observations["n_censored"], [1, 2])
    assert_array_equal(observations["n_after_observation"], [2, 0])
    assert_array_equal(observations["survival"], [1, 1])


@pytest.mark.parametrize("flags", [[0], [1], [0, 0]])
def test_single_object_and_terminal_multiple_events(flags):
    """Терминальные события не вызывают деления на ноль даже при строгом NumPy."""
    estimate = kaplan_meier_estimator([2] * len(flags), flags)
    with np.errstate(all="raise"):
        table = calculation_table(estimate)
        observations = observation_table(estimate)
    assert observations["n_after_observation"].iloc[-1] == 0
    if 0 in flags:
        assert np.isnan(table["greenwood_term"].iloc[-1])
        assert np.isnan(table["greenwood_sum"].iloc[-1])
        assert table["variance"].iloc[-1] == 0
    else:
        assert table.empty


@pytest.mark.parametrize("dataset", ["genfan", "tongue_diploid"])
def test_real_data_conservation_and_existing_estimates(dataset):
    """Проверить баланс риска, множители и совпадение с готовым ядром на реальных данных."""
    data = load_csv(ROOT / "data" / "real" / dataset / "observations.csv")
    estimate = kaplan_meier_estimator(data.times, data.censor_flags)
    before_times = estimate.data.times.copy()
    before_survival = estimate.survival.copy()
    table = calculation_table(estimate)
    observations = observation_table(estimate)
    for row in observations.itertuples(index=False):
        assert row.n_risk == np.count_nonzero(data.times >= row.time)
        assert row.n_after_observation == row.n_risk - row.n_failures - row.n_censored
        if row.n_failures == 0:
            assert row.survival == row.survival_before
    assert observations["n_failures"].sum() == np.count_nonzero(data.censor_flags == 0)
    assert observations["n_censored"].sum() == np.count_nonzero(data.censor_flags == 1)
    assert_array_equal(observations["n_after_observation"].to_numpy()[:-1], observations["n_risk"].to_numpy()[1:])
    assert_allclose(table["survival_before"] * table["survival_factor"], table["survival"], atol=ATOL, rtol=0)
    assert_allclose(table["greenwood_term"].cumsum(), table["greenwood_sum"], atol=ATOL, rtol=0)
    assert_allclose(table["variance"], greenwood_variance(estimate).variance, atol=ATOL, rtol=0)
    assert_array_equal(estimate.data.times, before_times)
    assert_array_equal(estimate.survival, before_survival)


def test_tables_do_not_share_mutable_state():
    """Редактирование поясняющей таблицы не меняет оценку и повторный результат."""
    estimate = kaplan_meier_estimator([1, 2, 3], [0, 1, 0])
    first = calculation_table(estimate)
    reference = first.copy(deep=True)
    first.loc[0, "survival"] = -1
    pd.testing.assert_frame_equal(calculation_table(estimate), reference)
    assert estimate.survival[0] > 0
