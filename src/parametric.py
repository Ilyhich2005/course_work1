"""Цензурированный ММП двухпараметрического распределения Вейбулла.

Адаптировано из приложения П2 учебного сайта Агамирова Л. В.:
http://g2.plzvpn.ru:3000/Stat/New/appendices2/p2.html
Снимок: report/sources/teacher-audit/agamirov-p2-code.py.txt.
Основа — WeibullMinFunction, minimize_scalar по квадрату профильной
невязки и восстановление масштаба; уравнения — §2.5.2 и П9.
В П2 b — форма, c — масштаб, k — число событий; здесь shape, scale, m.

Валидация, анализ существования ММП, логарифмические вычисления,
расширение области и проверки решения — дополнения проекта.
Квадрат невязки НЕ является отрицательным log L. Генератор,
ковариация и доверительные интервалы из П2 не переносятся.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from .data import SurvivalData


@dataclass(frozen=True)
class WeibullFitResult:
    """Параметры и численная диагностика; при неуспехе оценки отсутствуют.

    iterations — суммарное число итераций минимизатора, не расширений.
    score_residual — безразмерная невязка shape*g(shape).
    bounds — последняя проверенная область формы, expansions — её расширения.
    """

    data: SurvivalData
    status: Literal["ok", "no_events", "no_finite_mle", "numerical_failure"]
    message: str
    shape: float | None
    scale: float | None
    log_likelihood: float | None
    iterations: int
    score_residual: float | None
    rtol: float
    max_iter: int
    bounds: tuple[float, float] | None
    expansions: int

    def survival_at(self, times: ArrayLike) -> NDArray[np.float64]:
        """Вычислить модельную S(t), t>=0; вне наблюдения это экстраполяция.

        Не накладывает предел max(time): общий горизонт задаёт сценарий
        сравнения. Нулевое время обрабатывается отдельно, S(0)=1.
        """
        if self.status != "ok" or self.shape is None or self.scale is None:
            raise ValueError("Кривая Вейбулла недоступна: " + self.message)
        try:
            raw = np.asarray(times)
            if np.iscomplexobj(raw):
                raise ValueError("Комплексные времена недопустимы.")
            values = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Времена оценки должны быть вещественными числами.") from error
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("Времена оценки должны быть конечными и неотрицательными.")
        result = np.ones_like(values)
        positive = values > 0
        # Переполнение H соответствует S=0; underflow S также допустим.
        with np.errstate(over="ignore", under="ignore"):
            log_hazard = self.shape * (np.log(values[positive]) - np.log(self.scale))
            result[positive] = np.exp(-np.exp(log_hazard))
        return result


def _relative_logs(data: SurvivalData) -> NDArray[np.float64]:
    """Получить log(x/max(x)) без переполнения отношений и потери близких x."""
    maximum = data.observation_end
    logs = np.log(data.times) - np.log(maximum)
    near = data.times >= maximum / 2
    logs[near] = np.log1p((data.times[near] - maximum) / maximum)
    return logs


def _profile_score(shape: float, logs: NDArray[np.float64], event_mean: float) -> float:
    """Вычислить невязку П2 через устойчивые веса по всем наблюдениям."""
    with np.errstate(under="ignore"):
        weights = np.exp(shape * logs)
    weighted_mean = float(np.sum(weights * logs) / np.sum(weights))
    return 1.0 / shape + event_mean - weighted_mean


def _weibull_log_likelihood(data: SurvivalData, shape: float, scale: float) -> float:
    """Вычислить log L=сумма log f событий + сумма log S цензурирований.

    Вспомогательная функция для проверки постановки при заданной паре.
    Механизм независимого цензурирования не включён в L.
    """
    if not np.isfinite(shape) or not np.isfinite(scale) or shape <= 0 or scale <= 0:
        raise ValueError("Форма и масштаб должны быть конечными и положительными.")
    event_logs = np.log(data.times[data.censor_flags == 0])
    m = event_logs.size
    with np.errstate(over="ignore", under="ignore"):
        hazard_sum = float(np.sum(np.exp(shape * (np.log(data.times) - np.log(scale)))))
    return float(m * np.log(shape) - m * shape * np.log(scale)
                 + (shape - 1) * np.sum(event_logs) - hazard_sum)


def fit_weibull_mle(
    times: ArrayLike, censor_flags: ArrayLike, *, rtol: float = 1e-10, max_iter: int = 200
) -> WeibullFitResult:
    """Оценить форму и масштаб по всем наблюдениям, 0 — событие, 1 — потеря.

    Схема П2: минимизация g² и восстановление scale. Область (0.001,50)
    расширяется до смены знаков g, не более 100 раз. Минимум на границе
    не принимается. Повторная минимизация в локальной координате уменьшает
    влияние абсолютного допуска bounded; это не замена алгоритма корнем.
    rtol контролирует |shape*g|, max_iter — общий бюджет минимизатора.
    Неверный ввод вызывает ValueError; неопределённость/численная неудача
    возвращается статусом, чтобы не прерывать сравнение остальных методов.
    """
    data = SurvivalData(times, censor_flags)
    if isinstance(rtol, (bool, np.bool_)) or not isinstance(rtol, (int, float, np.integer, np.floating)):
        raise ValueError("rtol должен быть числом между 0 и 1.")
    rtol = float(rtol)
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol должен быть числом между 0 и 1.")
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter должен быть положительным целым числом.")
    max_iter = int(max_iter)
    iterations = 0
    expansions = 0
    bounds: tuple[float, float] | None = None

    def failure(status: Literal["no_events", "no_finite_mle", "numerical_failure"], message: str) -> WeibullFitResult:
        """Вернуть явную причину отсутствия параметров и накопленную диагностику."""
        return WeibullFitResult(data, status, message, None, None, None,
                                iterations, None, rtol, max_iter, bounds, expansions)

    event_mask = data.censor_flags == 0
    m = int(np.count_nonzero(event_mask))
    if m == 0:
        return failure("no_events", "Нет событий: конечная пара параметров не определяется.")
    if not np.any(data.times[event_mask] < data.observation_end):
        return failure("no_finite_mle", "Все события при максимальном времени: конечного ММП нет.")

    logs = _relative_logs(data)
    event_mean = float(np.mean(logs[event_mask]))
    lower, upper = 0.001, 50.0
    bounds = (lower, upper)
    try:
        # g строго убывает; скобка подтверждает существование внутреннего решения.
        for _ in range(101):
            low_score = _profile_score(lower, logs, event_mean)
            high_score = _profile_score(upper, logs, event_mean)
            if np.isfinite(low_score) and np.isfinite(high_score) and low_score > 0 > high_score:
                break
            if expansions == 100:
                return failure("numerical_failure", "Не удалось локализовать ММП за 100 расширений.")
            if low_score <= 0:
                lower /= 10
            if high_score >= 0:
                upper *= 10
            expansions += 1
            bounds = (lower, upper)
        else:
            return failure("numerical_failure", "Не удалось локализовать ММП.")

        reference = float(np.sqrt(lower) * np.sqrt(upper))
        center = 0.0
        left, right = lower / reference, upper / reference
        shape = reference
        residual = np.inf
        # Постоянное масштабирование g² сохраняет минимум исходной цели П2.
        for refinement in range(4):
            def objective(offset: float) -> float:
                """Квадрат невязки П2 в безразмерной локальной координате."""
                candidate = reference * (center + offset)
                score = reference * _profile_score(candidate, logs, event_mean)
                return score * score

            # bounded требует как минимум двух вычислений даже при maxiter=1.
            if max_iter - iterations < 2:
                return failure("numerical_failure", "Недостаточно оставшихся итераций для минимизации.")
            result = minimize_scalar(objective, bounds=(left, right), method="bounded",
                                     options={"xatol": rtol * 0.01, "maxiter": max_iter - iterations})
            iterations += int(result.nit)
            if not result.success or not np.isfinite(result.x) or not np.isfinite(result.fun):
                return failure("numerical_failure", "Минимизатор не сошёлся или вернул неконечный результат.")
            shape = float(reference * (center + result.x))
            residual = shape * _profile_score(shape, logs, event_mean)
            if not lower < shape < upper or not np.isfinite(residual):
                return failure("numerical_failure", "Минимум не является конечным внутренним решением.")
            if abs(residual) <= rtol:
                break
            if iterations >= max_iter:
                return failure("numerical_failure", "Исчерпан бюджет итераций при уточнении невязки.")
            # В bounded относительная погрешность зависит от координаты минимума.
            # Перенос минимума к нулю позволяет проверить строгую невязку.
            reference, center = shape, 1.0
            width = 1e-3 / (10 ** refinement)
            left = max(-width, lower / reference - center)
            right = min(width, upper / reference - center)
        if abs(residual) > rtol:
            return failure("numerical_failure", "Невязка профильного уравнения превышает rtol.")

        log_sum = float(logsumexp(shape * logs))
        log_ratio = log_sum - np.log(m)
        log_scale = np.log(data.observation_end) + log_ratio / shape
        with np.errstate(over="ignore", under="ignore"):
            scale = float(np.exp(log_scale))
        log_likelihood = float(m * np.log(shape) - m * log_ratio
                               + (shape - 1) * np.sum(logs[event_mask]) - m
                               - m * np.log(data.observation_end))
        if not np.isfinite(scale) or scale <= 0 or not np.isfinite(log_likelihood):
            return failure("numerical_failure", "Масштаб или log L не представимы конечным числом.")
    except (FloatingPointError, OverflowError, ValueError) as error:
        return failure("numerical_failure", "Численная ошибка при оценивании: " + str(error))
    return WeibullFitResult(data, "ok", "Конечный ММП найден; невязка проверена.",
                            shape, scale, log_likelihood, iterations, float(residual),
                            rtol, max_iter, bounds, expansions)
