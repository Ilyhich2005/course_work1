"""Медиана и ограниченное среднее время до отказа (RMST)."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from .kaplan_meier import KaplanMeierResult


@dataclass(frozen=True)
class ReliabilitySummary:
    """Характеристики надёжности с явным горизонтом интегрирования."""

    median: float | None
    median_status: str
    rmst: float
    tau: float


def median_survival(estimate: KaplanMeierResult) -> float | None:
    """Найти первое время с S(t)<=0.5 без интерполяции, иначе вернуть None."""
    for time, survival in zip(estimate.failure_times, estimate.survival):
        if survival <= 0.5:
            return float(time)
    return None


def _resolve_tau(estimate: KaplanMeierResult, tau: float | None) -> float:
    """Выбрать конец наблюдения по умолчанию и проверить допустимость горизонта."""
    if tau is None:
        return estimate.data.observation_end
    if isinstance(tau, bool) or not isinstance(tau, Real) or not np.isfinite(tau):
        raise ValueError("Горизонт tau должен быть конечным числом.")
    if not 0 < tau <= estimate.data.observation_end:
        raise ValueError("Горизонт tau должен быть положительным и не превышать конец наблюдения.")
    return float(tau)


def restricted_mean_survival_time(estimate: KaplanMeierResult, tau: float | None = None) -> float:
    """Вычислить RMST как сумму прямоугольников от 0 до tau, без экстраполяции.

    Включены начальный участок S=1 и последний неполный интервал. По умолчанию
    tau — максимальное время наблюдения, даже если последний отказ был раньше.
    """
    horizon = _resolve_tau(estimate, tau)
    area = 0.0
    previous_time = 0.0
    previous_survival = 1.0
    for time, survival in zip(estimate.failure_times, estimate.survival):
        if time >= horizon:
            break
        area += (float(time) - previous_time) * previous_survival
        previous_time = float(time)
        previous_survival = float(survival)
    area += (horizon - previous_time) * previous_survival
    return area


def reliability_summary(estimate: KaplanMeierResult, tau: float | None = None) -> ReliabilitySummary:
    """Вернуть медиану, пояснение её доступности, RMST и использованный tau."""
    horizon = _resolve_tau(estimate, tau)
    median = median_survival(estimate)
    status = "Определяется" if median is not None else "Не определяется в пределах наблюдения"
    rmst = restricted_mean_survival_time(estimate, horizon)
    return ReliabilitySummary(median, status, rmst, horizon)
