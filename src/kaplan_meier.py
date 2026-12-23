"""Собственная оценка Каплана–Мейера по логике лабораторного образца."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .data import SurvivalData


@dataclass(frozen=True)
class KaplanMeierResult:
    """Массивы в моменты отказов и исходные наблюдения для дальнейшего анализа.

    survival — правосторонне непрерывная оценка после отказов в данный момент.
    Начальная точка не включена в массивы таблицы отказов.
    """

    data: SurvivalData
    failure_times: NDArray[np.float64]
    n_risk: NDArray[np.int64]
    n_failures: NDArray[np.int64]
    survival: NDArray[np.float64]
    distribution: NDArray[np.float64]

    def step_curve(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Вернуть точки для step(where='post') от нуля до конца наблюдения.

        Если последний отказ раньше конца наблюдения, добавить горизонтальный
        хвост. При отсутствии отказов вернуть две точки с S=1.
        """
        curve_times = np.concatenate(([0.0], self.failure_times))
        curve_survival = np.concatenate(([1.0], self.survival))
        if curve_times[-1] < self.data.observation_end:
            curve_times = np.append(curve_times, self.data.observation_end)
            curve_survival = np.append(curve_survival, curve_survival[-1])
        return curve_times, curve_survival


def kaplan_meier_estimator(times: ArrayLike, censor_flags: ArrayLike) -> KaplanMeierResult:
    """Оценить S и F в уникальные моменты отказов, проверив исходные данные.

    Сохраняется логика образца mycode.py: под риском все наблюдения с time>=t,
    включая цензурированные в тот же момент; отказы имеют статус 0.
    Принимается независимое/неинформативное правое цензурирование.
    """
    data = SurvivalData(times, censor_flags)
    failure_times = np.unique(data.times[data.censor_flags == 0])
    n_risk = np.empty(failure_times.size, dtype=np.int64)
    n_failures = np.empty(failure_times.size, dtype=np.int64)
    survival = np.empty(failure_times.size, dtype=np.float64)

    current_survival = 1.0
    for index, time in enumerate(failure_times):
        n_risk[index] = np.count_nonzero(data.times >= time)
        n_failures[index] = np.count_nonzero((data.times == time) & (data.censor_flags == 0))
        current_survival *= 1.0 - n_failures[index] / n_risk[index]
        survival[index] = current_survival

    distribution = 1.0 - survival
    for values in (failure_times, n_risk, n_failures, survival, distribution):
        values.setflags(write=False)
    return KaplanMeierResult(data, failure_times, n_risk, n_failures, survival, distribution)
