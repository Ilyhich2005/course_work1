"""Демонстрация готового ядра: запуск из корня через python -m src.demo."""

from pathlib import Path

from .calculation_table import calculation_table, observation_table
from .characteristics import reliability_summary
from .data import load_csv
from .kaplan_meier import kaplan_meier_estimator
from .uncertainty import confidence_intervals


def main() -> None:
    """Показать движение риска, факторы Каплана–Мейера, Гринвуд и характеристики."""
    path = Path(__file__).resolve().parents[1] / "data" / "manual.csv"
    data = load_csv(path)
    estimate = kaplan_meier_estimator(data.times, data.censor_flags)
    intervals = confidence_intervals(estimate, method="auto")
    summary = reliability_summary(estimate)
    print("Ручной пример data/manual.csv (условные единицы времени)")
    print(f"Метод ДИ: {intervals.method}; доверительная вероятность: {intervals.confidence_level:.1%}")
    print(f"Размер выборки n={intervals.n}; степени свободы df={intervals.df}")
    print("Движение множества риска во все моменты наблюдения:")
    print(observation_table(estimate).to_string(index=False, float_format="%.6f"))
    print("Пошаговый расчёт Каплана–Мейера и Гринвуда в моменты событий:")
    print(calculation_table(estimate).to_string(index=False, float_format="%.6f"))
    print("Итоговая таблица с доверительными интервалами:")
    print(intervals.to_frame().to_string(index=False, float_format="%.6f"))
    median_text = f"{summary.median:g}" if summary.median is not None else summary.median_status
    print(f"Медиана: {median_text}")
    print(f"RMST(tau={summary.tau:g}): {summary.rmst:g}")
    print("Пояснения:")
    for message in intervals.warnings:
        print(f"- {message}")


if __name__ == "__main__":
    main()
