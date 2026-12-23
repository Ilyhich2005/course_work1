"""Небольшое воспроизводимое сравнение для консультации, не исследование покрытия."""

import argparse
from dataclasses import dataclass
import json
from numbers import Real
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .analysis import AnalysisResult, save_analysis
from .characteristics import reliability_summary
from .generate_data import ModelSample, save_sample, simulate_sample
from .kaplan_meier import kaplan_meier_estimator
from .uncertainty import ConfidenceIntervalResult, confidence_intervals


REGIMES = (("light", "Слабое", 40.0), ("moderate", "Умеренное", 14.0), ("heavy", "Сильное", 4.0))
METHODS = ("student", "normal", "loglog")


@dataclass(frozen=True)
class Comparison:
    """Модельные выборки и интервалы при общих T и базовых временах C."""

    samples: tuple[ModelSample, ...]
    intervals: tuple[tuple[ConfidenceIntervalResult, ...], ...]
    tau: float
    reference_time: float

    def table(self) -> pd.DataFrame:
        """Сравнить интервалы в одном времени, а RMST — до общего горизонта."""
        rows: list[dict] = []
        for (code, label, scale), sample, methods in zip(REGIMES, self.samples, self.intervals):
            for interval in methods:
                estimate = interval.estimate
                summary = reliability_summary(estimate, self.tau)
                index = int(np.searchsorted(estimate.failure_times, self.reference_time, side="right")) - 1
                survival = float(estimate.survival[index]) if index >= 0 else 1.0
                status = interval.status[index] if index >= 0 else "survival_one"
                lower = float(interval.lower[index]) if index >= 0 else np.nan
                upper = float(interval.upper[index]) if index >= 0 else np.nan
                rows.append({
                    "regime": code, "regime_label": label, "censoring_scale": scale,
                    "n": sample.data.n, "n_failures": int(np.count_nonzero(sample.data.censor_flags == 0)),
                    "n_censored": int(np.count_nonzero(sample.data.censor_flags == 1)),
                    "censoring_fraction": float(np.mean(sample.data.censor_flags)),
                    "method": interval.method, "confidence_level": interval.confidence_level,
                    "df": interval.df, "reference_time": self.reference_time,
                    "n_risk_at_reference": int(np.count_nonzero(sample.data.times >= self.reference_time)),
                    "survival_at_reference": survival, "lower": lower, "upper": upper,
                    "width": upper - lower, "interval_status": status,
                    "median": summary.median, "median_status": summary.median_status,
                    "rmst": summary.rmst, "tau": summary.tau,
                })
        return pd.DataFrame(rows)


def build_comparison(
    n: int = 20, seed: int = 42, tau: float = 5.0, reference_time: float = 2.0,
    confidence_level: float = 0.95,
) -> Comparison:
    """Построить три режима: одинаковые T, цензурирование C=scale*E с общим E.

    В каждом режиме E независимо от T. Это связанные сценарии одного опыта,
    не независимые повторения. Уменьшение scale усиливает цензурирование.
    """
    samples = tuple(simulate_sample(n, seed, censoring_scale=scale) for _, _, scale in REGIMES)
    if isinstance(confidence_level, bool) or not isinstance(confidence_level, Real) or not np.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("Доверительная вероятность должна быть числом между 0 и 1.")
    for horizon in (tau, reference_time):
        if isinstance(horizon, bool) or not isinstance(horizon, Real) or not np.isfinite(horizon) or horizon <= 0:
            raise ValueError("Горизонт RMST и время сравнения должны быть конечными положительными числами.")
    intervals = []
    for sample in samples:
        estimate = kaplan_meier_estimator(sample.data.times, sample.data.censor_flags)
        # Та же проверка горизонта, что в основном ядре; экстраполяции нет.
        reliability_summary(estimate, tau)
        reliability_summary(estimate, reference_time)
        intervals.append(tuple(confidence_intervals(estimate, 1 - confidence_level, method) for method in METHODS))
    return Comparison(samples, tuple(intervals), float(tau), float(reference_time))


def comparison_figure(comparison: Comparison) -> Figure:
    """Показать поточечные интервалы в одном времени горизонтальными отрезками."""
    table = comparison.table()
    figure = Figure(figsize=(9, 4.8), dpi=150)
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    labels = []
    colors = {"student": "C0", "normal": "C1", "loglog": "C2"}
    for index, row in enumerate(table.to_dict("records")):
        labels.append(f"{row['regime_label']} — {row['method']} (nᵣ={row['n_risk_at_reference']})")
        if row["interval_status"] == "ok":
            axes.plot([row["lower"], row["upper"]], [index, index], color=colors[row["method"]], linewidth=2)
            axes.plot(row["survival_at_reference"], index, "o", color=colors[row["method"]], markersize=4)
        else:
            axes.text(0.02, index, "Интервал недоступен", va="center", fontsize=8)
    axes.set_yticks(range(len(labels)), labels)
    axes.invert_yaxis()
    axes.set_xlim(0, 1)
    axes.set_xlabel(f"Вероятность безотказной работы S({comparison.reference_time:g})")
    axes.set_title("Модельные данные: сравнение методов ДИ\nТри режима цензурирования", fontsize=11)
    axes.grid(axis="x", alpha=0.25)
    level = comparison.intervals[0][0].confidence_level
    figure.text(0.02, 0.02, f"ДИ {level:.1%}, приближённые и поточечные; точки — оценка S, nᵣ — число под риском.\n"
                "Один связанный модельный опыт: это сравнение границ, не оценка покрытия.", fontsize=8)
    figure.subplots_adjust(left=0.35, right=0.97, top=0.87, bottom=0.2)
    return figure


def save_comparison(
    comparison: Comparison, run_name: str = "consultation",
    data_dir: str | Path = "data", output_dir: str | Path = "out", figures_dir: str | Path = "figures",
) -> dict[str, Path]:
    """Сохранить наборы, девять полных анализов и сравнение в новых каталогах."""
    if not isinstance(run_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_name):
        raise ValueError("Имя эксперимента: латинские буквы, цифры, дефис и подчёркивание.")
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update(f"{prefix}{index}" for prefix in ("COM", "LPT") for index in range(1, 10))
    if run_name.upper() in reserved:
        raise ValueError("Имя эксперимента зарезервировано в Windows.")
    roots = [Path(base).resolve() / run_name for base in (data_dir, output_dir, figures_dir)]
    for index, root in enumerate(roots):
        for other in roots[index + 1:]:
            if root.is_relative_to(other) or other.is_relative_to(root):
                raise ValueError("Каталоги данных, таблиц и графиков эксперимента должны быть раздельными.")
        if root.exists() or root.is_symlink():
            raise FileExistsError(f"Каталог уже существует: {root}. Выберите другое --run-name.")
    created: list[Path] = []
    figure = None
    try:
        for root in roots:
            root.mkdir(parents=True, exist_ok=False)
            created.append(root)
        data_root, out_root, figure_root = roots
        for (code, label, _), sample, methods in zip(REGIMES, comparison.samples, comparison.intervals):
            source = save_sample(sample, data_root / code)
            for interval in methods:
                result = AnalysisResult(source, interval, reliability_summary(interval.estimate, comparison.tau),
                                        "условные единицы", f"Модельные данные: {label.lower()} цензурирование")
                save_analysis(result, f"{code}-{interval.method}", out_root, figure_root)
        table_path = out_root / "comparison.csv"
        comparison.table().to_csv(table_path, index=False, encoding="utf-8-sig", na_rep="")
        metadata = {
            "kind": "Один связанный модельный опыт, не исследование покрытия",
            "n": comparison.samples[0].data.n, "seed": comparison.samples[0].seed,
            "failure_scale": comparison.samples[0].failure_scale,
            "censoring_scales": [scale for _, _, scale in REGIMES],
            "shared_failure_times": True, "shared_unit_censoring_times": True,
            "tau": comparison.tau, "reference_time": comparison.reference_time,
            "confidence_level": comparison.intervals[0][0].confidence_level,
            "methods": list(METHODS), "numpy_version": np.__version__,
            "notes": ["T общие; C=scale*E, где E независимо от T и общее для сценариев.",
                      "RMST сравнивается при общем tau; границы ДИ — при общем reference_time.",
                      "Стьюдент: рабочее правило df=n-1 требует подтверждения.",
                      "Не следует ожидать монотонного изменения ширины ДИ или медианы в одном опыте."],
        }
        (out_root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        figure = comparison_figure(comparison)
        image_path = figure_root / "comparison.png"
        figure.savefig(image_path, format="png", dpi=150)
    except Exception:
        for root in reversed(created):
            shutil.rmtree(root)
        raise
    finally:
        if figure is not None:
            figure.clear()
    return {"table": table_path, "figure": image_path, "data": roots[0], "metadata": roots[1] / "metadata.json"}


def main(argv: list[str] | None = None) -> int:
    """Запустить фиксированный небольшой эксперимент для консультации."""
    parser = argparse.ArgumentParser(description="Сравнение режимов и методов ДИ для консультации.", add_help=False)
    parser.add_argument("-h", "--help", action="help", help="Показать справку.")
    parser.add_argument("--run-name", default="consultation", help="Новое имя эксперимента (consultation).")
    args = parser.parse_args(argv)
    try:
        comparison = build_comparison()
        paths = save_comparison(comparison, args.run_name)
    except (ValueError, OSError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    print(comparison.table().to_string(index=False))
    print(f"Таблица: {paths['table']}\nГрафик: {paths['figure']}\nДанные: {paths['data']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
