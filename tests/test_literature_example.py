"""Независимые числа из Kaplan–Meier (1958), Table 464 и примера дисперсии."""

from numpy.testing import assert_allclose, assert_array_equal
import pytest

from src.kaplan_meier import kaplan_meier_estimator
from src.uncertainty import greenwood_variance


def test_kaplan_meier_original_table_464():
    """Воспроизвести опубликованные дроби Table 464 на печатной странице 464.

    Локальный источник: report/sources/kaplan-meier-1958.pdf, страница PDF 9.
    Это иллюстративный пример статьи, не реальный набор испытаний.
    """
    result = kaplan_meier_estimator(
        [0.8, 1.0, 2.7, 3.1, 5.4, 7.0, 9.2, 12.1],
        [0, 1, 1, 0, 0, 1, 0, 1],
    )
    assert_array_equal(result.failure_times, [0.8, 3.1, 5.4, 9.2])
    assert_array_equal(result.n_risk, [8, 5, 4, 2])
    assert_array_equal(result.n_failures, [1, 1, 1, 1])
    # Эталон — опубликованные дроби, а не результат нашей функции.
    assert_allclose(result.survival, [7 / 8, 7 / 10, 21 / 40, 21 / 80], atol=1e-12, rtol=0)
    times, survival = result.step_curve()
    assert times[-1] == 12.1
    assert survival[-1] == pytest.approx(21 / 80, abs=1e-12, rel=0)


def test_greenwood_original_rounded_example():
    """Сопоставить дисперсию при t=6 с опубликованным округлением 0.042.

    Печатная страница 467, страница PDF 12. Допуск 0.0005 — половина
    единицы последнего опубликованного знака, не точность внутренней формулы.
    """
    result = kaplan_meier_estimator(
        [0.8, 1.0, 2.7, 3.1, 5.4, 7.0, 9.2, 12.1],
        [0, 1, 1, 0, 0, 1, 0, 1],
    )
    # t=6 лежит между скачками 5.4 и 9.2, используется третья строка.
    assert result.failure_times[2] < 6 < result.failure_times[3]
    variance = greenwood_variance(result).variance[2]
    assert variance == pytest.approx(0.042, abs=0.0005, rel=0)
