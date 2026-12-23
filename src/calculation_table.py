"""Объясняющие таблицы по готовой оценке, без повторного оценивания S(t)."""

import numpy as np
import pandas as pd

from .kaplan_meier import KaplanMeierResult
from .uncertainty import STATUS_LABELS, greenwood_variance


def observation_table(estimate: KaplanMeierResult) -> pd.DataFrame:
    """Показать движение множества риска во все моменты наблюдения.

    События обрабатываются до цензурирования в тот же момент. Цензурирование
    уменьшает следующий риск, но само не меняет S. Значения S берутся из
    готовой оценки: слева от момента и после всех событий этого момента.
    """
    data = estimate.data
    times = np.unique(data.times)
    n_failures: list[int] = []
    n_censored: list[int] = []
    n_risk: list[int] = []
    n_after_failures: list[int] = []
    n_after_observation: list[int] = []
    remaining = data.n
    for time in times:
        failures = int(np.count_nonzero((data.times == time) & (data.censor_flags == 0)))
        censored = int(np.count_nonzero((data.times == time) & (data.censor_flags == 1)))
        n_risk.append(remaining)
        n_failures.append(failures)
        n_censored.append(censored)
        n_after_failures.append(remaining - failures)
        remaining -= failures + censored
        n_after_observation.append(remaining)

    levels = np.concatenate(([1.0], estimate.survival))
    before = np.searchsorted(estimate.failure_times, times, side="left")
    after = np.searchsorted(estimate.failure_times, times, side="right")
    return pd.DataFrame({
        "time": times,
        "n_risk": n_risk,
        "n_failures": n_failures,
        "n_censored": n_censored,
        "n_after_failures": n_after_failures,
        "n_after_observation": n_after_observation,
        "survival_before": levels[before],
        "survival": levels[after],
    })


def calculation_table(estimate: KaplanMeierResult) -> pd.DataFrame:
    """Развернуть факторы Каплана–Мейера и вклады Гринвуда в моменты событий.

    d_i/n_i — условная доля событий, не непрерывная интенсивность отказов.
    Сумма, дисперсия, SE и статусы получаются существующей функцией Гринвуда.
    При n_i=d_i слагаемое и сумма не определены (NaN); дисперсия 0 остаётся
    лишь прежним вычислительным соглашением с явным статусом. Без событий
    возвращается таблица с той же схемой и нулём строк.
    """
    observations = observation_table(estimate)
    event_rows = observations.loc[observations["n_failures"] > 0]
    greenwood = greenwood_variance(estimate)
    risk = estimate.n_risk
    failures = estimate.n_failures
    conditional_failure = failures / risk
    factor = 1.0 - conditional_failure
    greenwood_term = np.full(risk.size, np.nan, dtype=np.float64)
    for index in range(risk.size):
        n_i = int(risk[index])
        d_i = int(failures[index])
        if n_i > d_i:
            greenwood_term[index] = d_i / (n_i * (n_i - d_i))

    return pd.DataFrame({
        "time": estimate.failure_times,
        "n_risk": risk,
        "n_failures": failures,
        "n_censored": event_rows["n_censored"].to_numpy(),
        "conditional_failure": conditional_failure,
        "survival_factor": factor,
        "survival_before": event_rows["survival_before"].to_numpy(),
        "survival": estimate.survival,
        "greenwood_term": greenwood_term,
        "greenwood_sum": greenwood.cumulative_sum,
        "variance": greenwood.variance,
        "standard_error": greenwood.standard_error,
        "greenwood_status": [STATUS_LABELS[code] for code in greenwood.status],
    })
