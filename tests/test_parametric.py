"""Проверки адаптации П2: правдоподобие, П11, независимый fit и границы."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.stats import CensoredData, weibull_min

import src.parametric as parametric
from src.data import SurvivalData, load_csv
from src.parametric import (
    _profile_score,
    _relative_logs,
    _weibull_log_likelihood,
    fit_weibull_mle,
)


def test_likelihood_row_contributions():
    """События дают log f, потери log S, включая совпадающие времена."""
    data = SurvivalData([1, 2, 2, 4], [0, 0, 1, 1])
    shape, scale = 1.7, 3.2
    expected = sum(weibull_min.logpdf(data.times[data.censor_flags == 0], shape, scale=scale))
    expected += sum(weibull_min.logsf(data.times[data.censor_flags == 1], shape, scale=scale))
    assert _weibull_log_likelihood(data, shape, scale) == pytest.approx(expected, abs=1e-12)


def test_fixed_exponential_shape():
    """При фиксированном k=1 масштаб равен сумме ВСЕХ сроков / числу событий."""
    data = SurvivalData([1, 2, 3], [0, 0, 1])
    assert _weibull_log_likelihood(data, 1, 3) == pytest.approx(-2 * np.log(3) - 2)
    assert _weibull_log_likelihood(data, 1, 3) > _weibull_log_likelihood(data, 1, 1.5)


def test_profile_derivative():
    """Производная профильного log L равна m*g, независимо от минимизатора."""
    data = SurvivalData([1, 2, 3], [0, 0, 1])
    logs = _relative_logs(data)
    shape, h = 1.3, 1e-5
    likelihoods = []
    for k in [shape - h, shape + h]:
        scale = (sum(data.times ** k) / 2) ** (1 / k)
        likelihoods.append(_weibull_log_likelihood(data, k, scale))
    derivative = (likelihoods[1] - likelihoods[0]) / (2 * h)
    assert derivative == pytest.approx(2 * _profile_score(shape, logs, float(np.mean(logs[:2]))), abs=1e-9)


def test_manual_and_independent_root():
    """Ручной набор совпадает с независимым корнем, а не округлением П2."""
    result = fit_weibull_mle([1, 2, 3], [0, 0, 1])

    def independent_score(k):
        """Вычислить исходное уравнение напрямую на малых числах."""
        x = np.array([1., 2., 3.])
        return 1 / k + np.log(2) / 2 - sum(x ** k * np.log(x)) / sum(x ** k)

    root = brentq(independent_score, 0.1, 10, xtol=1e-13)
    scale = ((1 + 2 ** root + 3 ** root) / 2) ** (1 / root)
    assert result.status == "ok"
    assert result.shape == pytest.approx(root, rel=1e-9)
    assert result.scale == pytest.approx(scale, rel=1e-9)
    assert result.score_residual is not None and abs(result.score_residual) <= result.rtol
    assert result.log_likelihood == pytest.approx(_weibull_log_likelihood(result.data, root, scale), abs=1e-10)


def test_teacher_p11_published_parameters():
    """П11 §3, таблица 1: счётчики снятий раскрыты в 19 бинарных строк.

    Снимок: report/sources/teacher-audit/appendices2__p11.html.
    0.00005 — половина последнего напечатанного разряда, не точность ММП.
    """
    event_times = [.19, .78, .96, 1.31, 2.78, 4.85, 6.50, 7.35]
    withdrawals = [0, 0, 3, 0, 3, 0, 0, 5]
    times, flags = [], []
    for time, count in zip(event_times, withdrawals):
        times.extend([time] * (count + 1))
        flags.extend([0] + [1] * count)
    assert len(times) == 19 and sum(flags) == 11
    result = fit_weibull_mle(times, flags)
    assert result.status == "ok"
    assert result.shape == pytest.approx(.9743, abs=.00005, rel=0)
    assert result.scale == pytest.approx(9.2254, abs=.00005, rel=0)
    assert result.shape == pytest.approx(.9743233570268465, rel=1e-9)
    assert result.scale == pytest.approx(9.225424286385653, rel=1e-9)


@pytest.mark.parametrize("dataset", ["manual", "genfan", "tongue_diploid"])
def test_independent_scipy_censored_fit(dataset):
    """Сверить с независимым scipy.stats fit, loc явно фиксирован в нуле."""
    path = "data/manual.csv" if dataset == "manual" else f"data/real/{dataset}/observations.csv"
    data = load_csv(path)
    result = fit_weibull_mle(data.times, data.censor_flags)
    censored = CensoredData(uncensored=data.times[data.censor_flags == 0],
                            right=data.times[data.censor_flags == 1])
    shape, loc, scale = weibull_min.fit(censored, floc=0)
    assert result.status == "ok" and loc == 0
    # scipy.stats использует независимый многомерный оптимизатор с иными допусками.
    assert result.shape == pytest.approx(shape, rel=2e-4)
    assert result.scale == pytest.approx(scale, rel=2e-4)


def test_independent_two_dimensional_likelihood():
    """Свободная оптимизация log L по двум лог-параметрам подтверждает профиль."""
    data = SurvivalData([1, 2, 3, 4, 5], [0, 0, 1, 0, 0])

    def negative_log_likelihood(parameters):
        """Суммировать библиотечные вклады, не вызывая проверяемый профиль."""
        shape, scale = np.exp(parameters)
        events = data.times[data.censor_flags == 0]
        losses = data.times[data.censor_flags == 1]
        return -float(sum(weibull_min.logpdf(events, shape, scale=scale))
                      + sum(weibull_min.logsf(losses, shape, scale=scale)))

    independent = minimize(negative_log_likelihood, np.log([1., 3.]), method="Nelder-Mead",
                           options={"xatol": 1e-11, "fatol": 1e-11})
    result = fit_weibull_mle(data.times, data.censor_flags)
    assert independent.success and result.status == "ok"
    np.testing.assert_allclose([result.shape, result.scale], np.exp(independent.x), rtol=1e-7)
    assert result.log_likelihood == pytest.approx(-independent.fun, abs=1e-10)


@pytest.mark.parametrize("factor", [1e-200, 1e-50, 1., 1e50, 1e200])
def test_time_scaling(factor):
    """Смена единиц сохраняет форму, меняет масштаб и log L на -m*log(a)."""
    result = fit_weibull_mle(np.array([1., 2., 3.]) * factor, [0, 0, 1])
    original = fit_weibull_mle([1, 2, 3], [0, 0, 1])
    assert result.status == "ok"
    assert result.shape == pytest.approx(original.shape, rel=1e-9)
    assert result.scale / factor == pytest.approx(original.scale, rel=1e-9)
    assert result.log_likelihood == pytest.approx(original.log_likelihood - 2 * np.log(factor), abs=1e-9)


@pytest.mark.parametrize("times,flags,status", [
    ([1], [1], "no_events"), ([1, 2], [1, 1], "no_events"),
    ([1], [0], "no_finite_mle"), ([2, 2, 2], [0, 0, 1], "no_finite_mle"),
    ([1, 2, 2], [1, 0, 0], "no_finite_mle"),
])
def test_statistical_failure(times, flags, status):
    """Неопределённость оценки не превращается в параметры на границе."""
    result = fit_weibull_mle(times, flags)
    assert result.status == status
    assert result.shape is result.scale is result.log_likelihood is result.score_residual is None
    assert result.message and result.iterations == 0
    with pytest.raises(ValueError):
        result.survival_at([0, 1])


@pytest.mark.parametrize("times,flags", [([1, 2], [0, 1]), ([1, 1, 2], [0, 0, 1]),
                                         ([1, 2, 3], [0, 0, 0])])
def test_finite_mle_with_few_events(times, flags):
    """Одно событие с поздней потерей допускает ММП; без потерь также работаем."""
    assert fit_weibull_mle(times, flags).status == "ok"


def test_expand_original_teacher_upper_bound():
    """Форма может превышать 50; исходный диапазон П2 явно расширяется."""
    result = fit_weibull_mle([1, 1.001, 1.002], [0, 0, 1])
    assert result.status == "ok" and result.shape > 50
    assert result.expansions > 0 and result.bounds[1] > 50
    assert abs(result.score_residual) <= result.rtol


def test_extreme_range():
    """Разброс 400 порядков обрабатывается без x**k в исходных единицах."""
    with np.errstate(all="raise"):
        result = fit_weibull_mle([1e-200, 1, 1e200], [0, 0, 1])
    assert result.status == "ok"
    assert np.isfinite(result.scale) and np.isfinite(result.log_likelihood)


def test_lower_expansion_with_unrepresentable_scale():
    """Область расширяется ниже .001, но бесконечный float-масштаб не принимается."""
    with np.errstate(all="raise"):
        result = fit_weibull_mle([1e-300, 1e300], [0, 1])
    assert result.expansions > 0 and result.bounds[0] < .001
    assert result.status == "numerical_failure"
    assert "Масштаб" in result.message


def test_almost_equal_times():
    """Близкие различимые float-времена не объявляются одинаковыми из-за log."""
    result = fit_weibull_mle([1, np.nextafter(1., 2.)], [0, 1])
    assert result.status == "ok"
    assert result.shape > 1e14


def test_permutation_and_immutable_result():
    """Перестановки строк не меняют ММП, входы скопированы, результат заморожен."""
    times, flags = np.array([3., 1., 2.]), np.array([1, 0, 0])
    result = fit_weibull_mle(times, flags)
    other = fit_weibull_mle(times[::-1], flags[::-1])
    assert result.shape == pytest.approx(other.shape, rel=1e-12)
    assert result.scale == pytest.approx(other.scale, rel=1e-12)
    times[:] = 10
    flags[:] = 1
    np.testing.assert_array_equal(result.data.times, [1, 2, 3])
    with pytest.raises(ValueError):
        result.data.times[0] = 99
    with pytest.raises(FrozenInstanceError):
        result.shape = 99


def test_survival_values_and_extremes():
    """S(0)=1, S(scale)=exp(-1); большие/малые времена допустимо дают 0/1."""
    result = fit_weibull_mle([1, 2, 3], [0, 0, 1])
    with np.errstate(all="raise"):
        values = result.survival_at([0, 1e-300, result.scale, 1e300])
    np.testing.assert_allclose(values, [1, 1, np.exp(-1), 0], atol=1e-14)
    assert float(result.survival_at(0)) == 1
    assert result.survival_at([]).size == 0
    assert np.all(np.diff(result.survival_at(np.linspace(0, 10, 100))) <= 0)


@pytest.mark.parametrize("times", [[-1], [np.inf], [np.nan], [1j], ["нет"]])
def test_invalid_survival_times(times):
    """Модельная кривая проверяет время отдельно от исходных наблюдений."""
    with pytest.raises(ValueError):
        fit_weibull_mle([1, 2], [0, 1]).survival_at(times)


@pytest.mark.parametrize("times,flags", [([], []), ([0], [0]), ([np.nan], [0]),
                                          ([1, 2], [0]), ([1], [2]), ([[1]], [0])])
def test_invalid_data(times, flags):
    """Сохранена общая строгая валидация проекта."""
    with pytest.raises(ValueError):
        fit_weibull_mle(times, flags)


@pytest.mark.parametrize("options", [{"rtol": 0}, {"rtol": 1}, {"rtol": np.nan},
                                        {"rtol": True}, {"rtol": "a"}, {"max_iter": 0},
                                        {"max_iter": 1.5}, {"max_iter": True}])
def test_invalid_algorithm_options(options):
    """Невалидные настройки не скрываются за статистическим статусом."""
    with pytest.raises(ValueError):
        fit_weibull_mle([1, 2], [0, 1], **options)


def test_iteration_limit():
    """Недостаточный бюджет возвращает численную неудачу без параметров."""
    result = fit_weibull_mle([1, 2, 3], [0, 0, 1], max_iter=1)
    assert result.status == "numerical_failure"
    assert result.iterations <= result.max_iter
    assert result.shape is result.scale is None


@pytest.mark.parametrize("fake_x,fake_fun,success", [(1., 0., False), (np.nan, 0., True),
                                                       (1., np.inf, True), (1., 0., True)])
def test_optimizer_success_is_not_enough(monkeypatch, fake_x, fake_fun, success):
    """Проверяются неконечность и невязка, а не только success оптимизатора."""
    def fake_optimizer(*args, **kwargs):
        """Имитировать неудачу или ложный успех минимизатора."""
        return SimpleNamespace(x=fake_x, fun=fake_fun, success=success, nit=1)

    monkeypatch.setattr(parametric, "minimize_scalar", fake_optimizer)
    result = fit_weibull_mle([1, 2, 3], [0, 0, 1])
    assert result.status == "numerical_failure"
    assert result.shape is result.scale is None


def test_unrepresentable_scale():
    """Статистически существующий масштаб может не помещаться в float."""
    result = fit_weibull_mle([1e308, 1.7e308], [0, 1])
    assert result.status == "numerical_failure"
    assert result.shape is result.scale is None
