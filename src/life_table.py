"""Актуарная таблица жизни: собственная реализация adjusted-observed.

Источник формулы p=1−D/(N−C/2): Kaplan–Meier (1958), §4.1, с. 472,
выражение (4b). Код преподавателя для LT в обследованных материалах
не найден: report/notes/teacher_methods_audit.md. Интервалы (left,right]
и требование последней границы max(time) — соглашения проекта.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .data import SurvivalData


@dataclass(frozen=True)
class LifeTableResult:
    """Интервальные числа и оценка S на правых границах интервалов.

    edges содержит J+1 границ; остальные массивы — J значений.
    effective_risk=N−C/2 — условная поправка, не целочисленный риск.
    Внутриинтервальные S, медиана, RMST и интервалы точности не заданы.
    """

    data: SurvivalData
    edges: NDArray[np.float64]
    n_risk: NDArray[np.int64]
    n_events: NDArray[np.int64]
    n_censored: NDArray[np.int64]
    effective_risk: NDArray[np.float64]
    conditional_survival: NDArray[np.float64]
    survival: NDArray[np.float64]

    def to_frame(self) -> pd.DataFrame:
        """Вернуть отдельную таблицу всех интервалов, включая пустые.

        left исключена, right включена; survival относится к right.
        Начальная S(0)=1 не добавляется как фиктивный интервал.
        """
        return pd.DataFrame(
            {
                "left": self.edges[:-1],
                "right": self.edges[1:],
                "n_risk": self.n_risk,
                "n_events": self.n_events,
                "n_censored": self.n_censored,
                "effective_risk": self.effective_risk,
                "conditional_survival": self.conditional_survival,
                "survival": self.survival,
            }
        )


def _validate_edges(edges: ArrayLike, observation_end: float) -> NDArray[np.float64]:
    """Проверить сетку от 0 до конца наблюдения и вернуть её отдельную копию."""
    try:
        raw_edges = np.asarray(edges)
        if np.iscomplexobj(raw_edges):
            raise ValueError("Комплексные границы недопустимы.")
        values = np.asarray(raw_edges, dtype=np.float64).copy()
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Границы интервалов должны быть вещественными числами.") from error

    if values.ndim != 1 or values.size < 2:
        raise ValueError("Границы интервалов должны быть одномерным массивом из хотя бы двух чисел.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Границы интервалов должны быть конечными, без пропусков.")
    if values[0] != 0:
        raise ValueError("Первая граница интервалов должна быть равна 0.")
    if not np.all(values[1:] > values[:-1]):
        raise ValueError("Границы интервалов должны строго возрастать.")
    if values[-1] != observation_end:
        raise ValueError("Последняя граница должна точно совпадать с максимальным временем наблюдения.")
    return values


def actuarial_life_table(
    times: ArrayLike, censor_flags: ArrayLike, *, edges: ArrayLike
) -> LifeTableResult:
    """Оценить S на правых границах явно заданных интервалов (left,right].

    Статусы: 0 — событие, 1 — правое цензурирование. N — число объектов
    с time>left, D/C — числа событий/потерь в интервале; p=1−D/(N−C/2).
    Предполагаются неинформативное цензурирование и приемлемость половинной
    поправки внутри интервала. При концентрации потерь у правой границы
    эта поправка может быть неадекватна; скрытого исправления нет.
    Сетка обязана покрывать все наблюдения от 0 до max(time) точно.
    Результат зависит от группировки и не задаёт интерполяции между узлами.
    """
    data = SurvivalData(times, censor_flags)
    interval_edges = _validate_edges(edges, data.observation_end)
    n_intervals = interval_edges.size - 1
    n_risk = np.empty(n_intervals, dtype=np.int64)
    n_events = np.empty(n_intervals, dtype=np.int64)
    n_censored = np.empty(n_intervals, dtype=np.int64)
    effective_risk = np.empty(n_intervals, dtype=np.float64)
    conditional_survival = np.empty(n_intervals, dtype=np.float64)
    survival = np.empty(n_intervals, dtype=np.float64)

    current_risk = data.n
    current_survival = 1.0
    for index in range(n_intervals):
        left, right = interval_edges[index], interval_edges[index + 1]
        in_interval = (data.times > left) & (data.times <= right)
        n_risk[index] = current_risk
        n_events[index] = np.count_nonzero(in_interval & (data.censor_flags == 0))
        n_censored[index] = np.count_nonzero(in_interval & (data.censor_flags == 1))
        effective_risk[index] = current_risk - n_censored[index] / 2.0
        removed = int(n_events[index] + n_censored[index])
        # При корректной сетке объект с time=max(time) обеспечивает N>0.
        if removed > current_risk or effective_risk[index] <= 0:
            raise RuntimeError("Нарушен баланс риска при построении таблицы жизни.")
        conditional_survival[index] = 1.0 - n_events[index] / effective_risk[index]
        current_survival *= conditional_survival[index]
        survival[index] = current_survival
        current_risk -= removed

    if current_risk != 0:
        raise RuntimeError("В таблицу жизни попали не все наблюдения.")
    for values in (
        interval_edges, n_risk, n_events, n_censored, effective_risk, conditional_survival, survival
    ):
        values.setflags(write=False)
    return LifeTableResult(
        data, interval_edges, n_risk, n_events, n_censored,
        effective_risk, conditional_survival, survival
    )
