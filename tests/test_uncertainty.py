"""Проверки Гринвуда, квантилей, преобразований и доступности интервалов."""

from dataclasses import replace
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from src.kaplan_meier import kaplan_meier_estimator
from src.uncertainty import confidence_intervals, greenwood_variance


ATOL = 1e-12


@pytest.fixture
def manual_estimate():
    """Вернуть ручной пример с тремя внутренними точками и терминальным нулём."""
    return kaplan_meier_estimator([1, 2, 3, 4, 5], [0, 0, 1, 0, 0])


def test_greenwood_manual(manual_estimate):
    """Проверить вручную суммы 1/20, 1/20+1/12 и добавление 1/2."""
    with np.errstate(all="raise"):
        result = greenwood_variance(manual_estimate)
    assert_allclose(result.cumulative_sum[:3], [1 / 20, 2 / 15, 19 / 30], atol=ATOL, rtol=0)
    assert_allclose(result.variance, [0.032, 0.048, 0.057, 0], atol=ATOL, rtol=0)
    assert_allclose(result.standard_error, np.sqrt([0.032, 0.048, 0.057, 0]), atol=ATOL, rtol=0)
    assert np.isnan(result.cumulative_sum[-1])
    assert result.status == ("ok", "ok", "ok", "terminal_zero")


def test_greenwood_without_censoring():
    """Для полной выборки Гринвуд во внутренних точках равен S*(1-S)/n."""
    estimate = kaplan_meier_estimator([1, 2, 2, 4, 5], [0] * 5)
    result = greenwood_variance(estimate)
    expected = estimate.survival * (1 - estimate.survival) / 5
    assert_allclose(result.variance, expected, atol=ATOL, rtol=0)


def test_greenwood_ties():
    """При двух отказах и цензурировании в один момент используется полное n_i."""
    estimate = kaplan_meier_estimator([1, 2, 2, 2, 4], [1, 0, 0, 1, 0])
    result = greenwood_variance(estimate)
    assert_allclose(result.variance, [0.0625, 0], atol=ATOL, rtol=0)


@pytest.mark.parametrize("method,quantile,df", [
    ("normal", 1.959963984540054, None),
    ("student", 2.7764451051977987, 4),
    ("auto", 2.7764451051977987, 4),
])
def test_linear_intervals_manual(manual_estimate, method, quantile, df):
    """Проверить положительные квантили и обрезанные линейные границы."""
    result = confidence_intervals(manual_estimate, method=method)
    assert result.quantile == pytest.approx(quantile, abs=ATOL, rel=0)
    expected_lower = [max(0, s - quantile * math.sqrt(v)) for s, v in zip([0.8, 0.6, 0.3], [0.032, 0.048, 0.057])]
    expected_upper = [min(1, s + quantile * math.sqrt(v)) for s, v in zip([0.8, 0.6, 0.3], [0.032, 0.048, 0.057])]
    assert_allclose(result.lower[:3], expected_lower, atol=ATOL, rtol=0)
    assert_allclose(result.upper[:3], expected_upper, atol=ATOL, rtol=0)
    assert result.df == df
    assert result.n == 5
    assert result.confidence_level == pytest.approx(0.95, abs=ATOL, rel=0)
    assert result.requested_method == method
    assert result.method == ("student" if method == "auto" else method)
    assert result.status[-1] == "survival_zero"
    assert np.isnan(result.lower[-1]) and np.isnan(result.upper[-1])


def test_loglog_manual(manual_estimate):
    """Независимо вычислить скалярное обратное преобразование и порядок границ."""
    result = confidence_intervals(manual_estimate, method="loglog")
    s = 0.6
    theta = math.log(-math.log(s))
    theta_se = math.sqrt(0.048) / (s * abs(math.log(s)))
    q = 1.959963984540054
    expected_lower = math.exp(-math.exp(theta + q * theta_se))
    expected_upper = math.exp(-math.exp(theta - q * theta_se))
    assert result.lower[1] == pytest.approx(expected_lower, abs=ATOL, rel=0)
    assert result.upper[1] == pytest.approx(expected_upper, abs=ATOL, rel=0)
    assert 0 < result.lower[1] < s < result.upper[1] < 1
    assert result.df is None
    assert result.status[-1] == "survival_zero"


@pytest.mark.parametrize("n,method,df", [(30, "student", 29), (31, "normal", None)])
def test_auto_uses_original_sample_size(n, method, df):
    """Порог auto использует исходное n, а не число отказов или текущее n_i."""
    estimate = kaplan_meier_estimator(np.arange(1, n + 1), [1] * (n - 2) + [0, 1])
    result = confidence_intervals(estimate)
    assert result.n == n
    assert estimate.n_risk[0] == 2
    assert result.method == method
    assert result.df == df


@pytest.mark.parametrize("method", ["normal", "student", "loglog", "auto"])
def test_all_censored(method):
    """Пустая таблица отказов сопровождается сообщением о недоступности ДИ."""
    estimate = kaplan_meier_estimator([1, 2, 5], [1, 1, 1])
    result = confidence_intervals(estimate, method=method)
    assert result.lower.size == result.upper.size == 0
    assert result.greenwood.variance.size == 0
    assert result.status == ()
    assert any("Отказов нет" in message for message in result.warnings)
    assert result.to_frame().empty
    assert "interval_status" in result.to_frame().columns


@pytest.mark.parametrize("method", ["normal", "student", "loglog", "auto"])
@pytest.mark.parametrize("flag", [0, 1])
def test_single_object(method, flag):
    """Единственный объект не вызывает деления на ноль или некорректного логарифма."""
    estimate = kaplan_meier_estimator([1], [flag])
    with np.errstate(all="raise"):
        result = confidence_intervals(estimate, method=method)
    if flag == 0:
        assert result.greenwood.variance[0] == 0
        assert result.status == ("survival_zero",)
        assert np.isnan(result.lower[0]) and np.isnan(result.upper[0])
    else:
        assert result.lower.size == 0
    if method in ("auto", "student"):
        assert result.quantile is None
        assert result.df == 0
        assert any("df=0" in message for message in result.warnings)


def test_survival_one_guard(manual_estimate):
    """Отдельно проверить защиту S=1, подставив граничное значение в результат."""
    boundary = replace(manual_estimate, survival=np.ones(4))
    with np.errstate(all="raise"):
        result = confidence_intervals(boundary, method="loglog")
    assert result.status == ("survival_one",) * 4
    assert np.all(np.isnan(result.lower))
    assert np.all(np.isnan(result.upper))


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 2, np.nan, np.inf, None, "0.05", True, [0.05], 1e-300])
def test_invalid_alpha(manual_estimate, alpha):
    """Отклонить недопустимый уровень значимости и недоступную машинную точность."""
    with pytest.raises(ValueError, match="alpha"):
        confidence_intervals(manual_estimate, alpha=alpha)


@pytest.mark.parametrize("method", ["unknown", "Student", "", None, [], 1])
def test_invalid_method(manual_estimate, method):
    """Отклонить неизвестный метод с понятным сообщением."""
    with pytest.raises(ValueError, match="Метод"):
        confidence_intervals(manual_estimate, method=method)


@pytest.mark.parametrize("method", ["normal", "student", "loglog"])
def test_higher_confidence_is_wider(manual_estimate, method):
    """Повышение доверительной вероятности расширяет интервалы во внутренних точках."""
    narrow = confidence_intervals(manual_estimate, alpha=0.2, method=method)
    wide = confidence_intervals(manual_estimate, alpha=0.01, method=method)
    assert np.all(wide.lower[:3] <= narrow.lower[:3])
    assert np.all(wide.upper[:3] >= narrow.upper[:3])
    assert np.all(wide.lower[:3] <= manual_estimate.survival[:3])
    assert np.all(wide.upper[:3] >= manual_estimate.survival[:3])


def test_table_and_readonly_results(manual_estimate):
    """В таблице доступны статусы терминального нуля и отсутствующие границы."""
    result = confidence_intervals(manual_estimate)
    table = result.to_frame()
    assert_array_equal(table["time"], [1, 2, 4, 5])
    assert_allclose(table["variance"], [0.032, 0.048, 0.057, 0], atol=ATOL, rtol=0)
    assert "соглашению" in table.iloc[-1]["greenwood_status"]
    assert "недоступен" in table.iloc[-1]["interval_status"]
    assert np.isnan(table.iloc[-1]["lower"])
    assert any("вырождается" in message for message in result.warnings)
    for values in (result.lower, result.upper, result.greenwood.variance, result.greenwood.standard_error, result.greenwood.cumulative_sum):
        assert not values.flags.writeable
