"""Нельсон–Аален и exp(−H): собственная реализация по проверенной литературе.

Формула приращений d/n: Therneau (2026), с. 16; учебный контроль —
NIST §8.2.2.2. Готовый код NA в проверенных материалах преподавателя
не найден; границы поиска — report/notes/teacher_methods_audit.md.
Подсчёт риска time>=t сохраняет соглашение лабораторного образца для KM.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .data import SurvivalData


@dataclass(frozen=True)
class NelsonAalenResult:
    """Накопленный риск и выживание в уникальные моменты событий.

    Массивы содержат значения после событий, без начальной точки.
    survival=exp(−cumulative_hazard) — не произведение Каплана–Мейера.
    data сохраняет наблюдения, включая цензурированные, и горизонт анализа.
    """

    data: SurvivalData
    failure_times: NDArray[np.float64]
    n_risk: NDArray[np.int64]
    n_failures: NDArray[np.int64]
    hazard_increments: NDArray[np.float64]
    cumulative_hazard: NDArray[np.float64]
    survival: NDArray[np.float64]

    def step_curve(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Вернуть точки S для step(where='post') от 0 до конца наблюдения.

        Без событий S=1. После последнего события добавляется горизонтальный
        участок до максимального наблюдаемого времени, без экстраполяции.
        """
        curve_times = np.concatenate(([0.0], self.failure_times))
        curve_survival = np.concatenate(([1.0], self.survival))
        if curve_times[-1] < self.data.observation_end:
            curve_times = np.append(curve_times, self.data.observation_end)
            curve_survival = np.append(curve_survival, curve_survival[-1])
        return curve_times, curve_survival

    def to_frame(self) -> pd.DataFrame:
        """Вернуть отдельную таблицу событий с приращениями, H и exp(−H).

        Начальная точка и моменты только цензурирования в таблицу не входят.
        Дисперсия Гринвуда и интервалы KM к этой оценке не переносятся.
        """
        return pd.DataFrame(
            {
                "time": self.failure_times,
                "n_risk": self.n_risk,
                "n_failures": self.n_failures,
                "hazard_increment": self.hazard_increments,
                "cumulative_hazard": self.cumulative_hazard,
                "survival": self.survival,
            }
        )


def nelson_aalen_estimator(times: ArrayLike, censor_flags: ArrayLike) -> NelsonAalenResult:
    """Оценить H=Σd_i/n_i и S=exp(−H) при правом цензурировании.

    Статусы: 0 — событие, 1 — цензурирование. Под риском все объекты
    с time>=t, включая цензурированные в тот же момент. Совпавшие события
    дают одно приращение d/n, без поправки Флеминга–Харрингтона.
    При n=d приращение равно 1: S не обнуляется принудительно, в отличие
    от терминального множителя KM. Предполагается неинформативное
    цензурирование; алгоритм не проверяет эту статистическую предпосылку.
    """
    data = SurvivalData(times, censor_flags)
    failure_times = np.unique(data.times[data.censor_flags == 0])
    n_risk = np.empty(failure_times.size, dtype=np.int64)
    n_failures = np.empty(failure_times.size, dtype=np.int64)
    hazard_increments = np.empty(failure_times.size, dtype=np.float64)
    cumulative_hazard = np.empty(failure_times.size, dtype=np.float64)

    current_hazard = 0.0
    for index, time in enumerate(failure_times):
        n_risk[index] = np.count_nonzero(data.times >= time)
        n_failures[index] = np.count_nonzero((data.times == time) & (data.censor_flags == 0))
        hazard_increments[index] = n_failures[index] / n_risk[index]
        current_hazard += hazard_increments[index]
        cumulative_hazard[index] = current_hazard

    survival = np.exp(-cumulative_hazard)
    for values in (failure_times, n_risk, n_failures, hazard_increments, cumulative_hazard, survival):
        values.setflags(write=False)
    return NelsonAalenResult(
        data, failure_times, n_risk, n_failures, hazard_increments, cumulative_hazard, survival
    )
