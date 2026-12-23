"""Гринвуд и приближённые поточечные интервалы по соглашениям TASKS.md."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm, t

from .kaplan_meier import KaplanMeierResult


STATUS_LABELS = {
    "ok": "Доступен",
    "terminal_zero": "Терминальный ноль: дисперсия 0 по вычислительному соглашению",
    "survival_zero": "S=0: интервал недоступен",
    "survival_one": "S=1: интервал недоступен",
    "insufficient_df": "Недостаточно степеней свободы для интервала Стьюдента",
}


@dataclass(frozen=True)
class GreenwoodResult:
    """Дисперсия, SE и статусы в моменты отказов; массивы только для чтения.

    При n_i=d_i сумма Гринвуда не определена: cumulative_sum содержит NaN,
    variance и standard_error равны 0 лишь по вычислительному соглашению.
    """

    cumulative_sum: NDArray[np.float64]
    variance: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    status: tuple[str, ...]


@dataclass(frozen=True)
class ConfidenceIntervalResult:
    """Поточечные интервалы и метаданные; недоступные границы представлены NaN.

    status содержит машинные коды из STATUS_LABELS. warnings — русские
    пояснения к процедуре, не перехватываемые предупреждения Python.
    """

    estimate: KaplanMeierResult
    greenwood: GreenwoodResult
    requested_method: str
    method: str
    confidence_level: float
    n: int
    df: int | None
    quantile: float | None
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    status: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_frame(self) -> pd.DataFrame:
        """Создать таблицу в моменты отказов с русскими пояснениями статусов."""
        return pd.DataFrame({
            "time": self.estimate.failure_times,
            "n_risk": self.estimate.n_risk,
            "n_failures": self.estimate.n_failures,
            "survival": self.estimate.survival,
            "distribution": self.estimate.distribution,
            "variance": self.greenwood.variance,
            "standard_error": self.greenwood.standard_error,
            "greenwood_status": [STATUS_LABELS[code] for code in self.greenwood.status],
            "lower": self.lower,
            "upper": self.upper,
            "interval_status": [STATUS_LABELS[code] for code in self.status],
        })


def greenwood_variance(estimate: KaplanMeierResult) -> GreenwoodResult:
    """Накопить сумму d_i/[n_i*(n_i-d_i)] за один проход по моментам отказов.

    Дисперсия равна S(t)^2, умноженному на накопленную сумму. Терминальное
    n_i=d_i обрабатывается до деления, с явным статусом вырождения формулы.
    """
    size = estimate.failure_times.size
    cumulative_sum = np.empty(size, dtype=np.float64)
    variance = np.empty(size, dtype=np.float64)
    status: list[str] = []
    running_sum = 0.0
    for index in range(size):
        n_risk = int(estimate.n_risk[index])
        n_failures = int(estimate.n_failures[index])
        if n_risk == n_failures:
            cumulative_sum[index] = np.nan
            variance[index] = 0.0
            status.append("terminal_zero")
            continue
        running_sum += n_failures / (n_risk * (n_risk - n_failures))
        cumulative_sum[index] = running_sum
        variance[index] = estimate.survival[index] ** 2 * running_sum
        status.append("ok")

    standard_error = np.sqrt(variance)
    for values in (cumulative_sum, variance, standard_error):
        values.setflags(write=False)
    return GreenwoodResult(cumulative_sum, variance, standard_error, tuple(status))


def confidence_intervals(
    estimate: KaplanMeierResult, alpha: float = 0.05, method: str = "auto"
) -> ConfidenceIntervalResult:
    """Построить приближённые поточечные, а не одновременные интервалы.

    student и normal: S ± q*SE с обрезанием границ до [0,1]. Обрезание —
    численное ограничение, не исправление покрытия. auto: исходное n<=30
    ведёт к student с df=n-1, иначе normal; это рабочая рекомендация до сверки.
    loglog: нормальный квантиль на шкале log(-log(S)); при обратном
    убывающем преобразовании границы меняются местами. S=0 и S=1 исключены.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("Параметр alpha должен быть конечным числом строго между 0 и 1.")
    if not isinstance(method, str) or method not in ("auto", "student", "normal", "loglog"):
        raise ValueError("Метод должен быть одним из: auto, student, normal, loglog.")
    probability = 1.0 - float(alpha) / 2.0
    if probability == 1.0:
        raise ValueError("Параметр alpha слишком мал для вычисления квантиля с машинной точностью.")

    n = estimate.data.n
    resolved_method = method
    if method == "auto":
        resolved_method = "student" if n <= 30 else "normal"
    df = n - 1 if resolved_method == "student" else None
    quantile: float | None = None
    messages = ["Все интервалы приближённые и поточечные, не одновременные полосы."]
    if resolved_method == "student":
        messages.append("Правило n<=30 и df=n-1 для Стьюдента требует подтверждения преподавателем.")
        if df == 0:
            messages.append("При n=1 интервал Стьюдента недоступен: df=0; сама кривая определена.")
        else:
            quantile = float(t.ppf(probability, df=df))
    else:
        quantile = float(norm.ppf(probability))
    if quantile is not None and not np.isfinite(quantile):
        raise ValueError("Не удалось получить конечный квантиль для указанного alpha.")

    greenwood = greenwood_variance(estimate)
    lower = np.full(estimate.failure_times.size, np.nan, dtype=np.float64)
    upper = np.full(estimate.failure_times.size, np.nan, dtype=np.float64)
    status: list[str] = []
    for index, survival in enumerate(estimate.survival):
        if survival == 0:
            status.append("survival_zero")
            continue
        if survival == 1:
            status.append("survival_one")
            continue
        if quantile is None:
            status.append("insufficient_df")
            continue
        standard_error = greenwood.standard_error[index]
        if resolved_method == "loglog":
            theta = np.log(-np.log(survival))
            theta_se = standard_error / (survival * abs(np.log(survival)))
            # При переполнении внутренней exp предел обратного преобразования
            # равен 0; при потере малых чисел — 1. S не заменяется на epsilon.
            with np.errstate(over="ignore", under="ignore"):
                lower[index] = np.exp(-np.exp(theta + quantile * theta_se))
                upper[index] = np.exp(-np.exp(theta - quantile * theta_se))
        else:
            lower[index] = max(0.0, survival - quantile * standard_error)
            upper[index] = min(1.0, survival + quantile * standard_error)
        status.append("ok")

    if "terminal_zero" in greenwood.status:
        messages.append("При n_i=d_i дисперсия 0 — вычислительное соглашение; формула Гринвуда вырождается.")
    if estimate.failure_times.size == 0:
        messages.append("Отказов нет: S=1 на интервале наблюдения, интервалы принятой процедурой недоступны.")
    elif any(code != "ok" for code in status):
        messages.append("Граничные или недоступные интервалы отмечены статусом; их границы отсутствуют (NaN).")
    lower.setflags(write=False)
    upper.setflags(write=False)
    return ConfidenceIntervalResult(
        estimate, greenwood, method, resolved_method, 1.0 - float(alpha), n, df,
        quantile, lower, upper, tuple(status), tuple(messages),
    )
