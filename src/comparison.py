"""Сопоставление точечных оценок на общих данных и горизонте.

Постановка/источники: report/notes/comparison_methods.md, SOURCES.md.
Оцениватели не переопределяются: Weibull — адаптация П2 Агамирова,
KM — по лабораторному образцу, NA/LT — отдельные реализации проекта.
Запуск: python -m src.comparison CSV --intervals 5 --run-name NAME.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import sys

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
import scipy

from .data import load_csv
from .kaplan_meier import KaplanMeierResult, kaplan_meier_estimator
from .life_table import LifeTableResult, actuarial_life_table
from .nelson_aalen import NelsonAalenResult, nelson_aalen_estimator
from .parametric import WeibullFitResult, fit_weibull_mle


@dataclass(frozen=True)
class ComparisonResult:
    """Готовые оценки, происхождение входа и соглашения одного сравнения."""

    source: Path
    source_sha256: str
    km: KaplanMeierResult
    na: NelsonAalenResult
    lt: LifeTableResult
    weibull: WeibullFitResult
    time_unit: str
    title: str
    grid_note: str

    @property
    def warnings(self) -> tuple[str, ...]:
        """Вернуть ограничения сравнения и наблюдаемые особенности без домыслов."""
        notes = [
            "Предполагается независимое/неинформативное правое цензурирование; расчёт его не проверяет.",
            "Различие кривых не является ошибкой относительно неизвестной истины; лучший метод не назначается.",
            "Показаны только точечные оценки, без ДИ; Гринвуд не переносится на другие методы.",
            "LT определена на узлах: внутриинтервальная интерполяция не задана.",
            "Поправка LT N−C/2 предполагает приемлемое расположение потерь внутри интервала.",
            "Для LT опубликованный независимый числовой эталон ещё не найден.",
            "Сходимость Weibull не подтверждает модель; экстраполяция за горизонт наблюдения не показана.",
            self.grid_note,
        ]
        data = self.km.data
        losses = data.times[data.censor_flags == 1]
        at_end = int(np.count_nonzero(losses == data.observation_end))
        if at_end:
            notes.append(f"Цензурирований точно на конце наблюдения: {at_end}. Половинная поправка LT может быть неточной; причина снятия из времён не устанавливается.")
        if self.weibull.status != "ok":
            notes.append(f"Weibull недоступен ({self.weibull.status}): {self.weibull.message}")
        return tuple(notes)

    def to_frame(self) -> pd.DataFrame:
        """Сопоставить S в нуле и на правых границах LT, после событий при t."""
        nodes = self.lt.edges
        km_positions = np.searchsorted(self.km.failure_times, nodes, side="right")
        na_positions = np.searchsorted(self.na.failure_times, nodes, side="right")
        weibull_values = np.full(nodes.size, np.nan)
        if self.weibull.status == "ok":
            weibull_values = self.weibull.survival_at(nodes)
        return pd.DataFrame({
            "time": nodes.copy(),
            "survival_km": np.concatenate(([1.0], self.km.survival))[km_positions],
            "survival_na": np.concatenate(([1.0], self.na.survival))[na_positions],
            "survival_lt": np.concatenate(([1.0], self.lt.survival)),
            "survival_weibull": weibull_values,
            "weibull_status": self.weibull.status,
        })

    def summary(self) -> dict:
        """Подготовить строгий JSON: вход, сетка, параметры, источники и ограничения."""
        data = self.km.data
        events = int(np.count_nonzero(data.censor_flags == 0))
        fit = self.weibull
        return {
            "format_version": 1,
            "input_file": str(self.source), "input_sha256": self.source_sha256,
            "title": self.title, "time_unit": self.time_unit,
            "n": data.n, "n_events": events, "n_censored": data.n - events,
            "censoring_fraction": (data.n - events) / data.n,
            "horizon": data.observation_end, "edges": self.lt.edges.tolist(),
            "grid_note": self.grid_note, "lt_intervals": "(left,right]",
            "evaluation": "В нуле и на правых границах LT, после всех событий <= t",
            "weibull": {key: getattr(fit, key) for key in (
                "status", "message", "shape", "scale", "log_likelihood", "iterations",
                "score_residual", "rtol", "max_iter", "bounds", "expansions")},
            "sources": {
                "specification": "report/notes/comparison_methods.md",
                "registry": "SOURCES.md",
                "km": "Лабораторный образец; Kaplan–Meier (1958)",
                "na": "Therneau (2026), с. 16; d/n без FH-поправки",
                "lt": "Kaplan–Meier (1958), §4.1, с. 472, (4b)",
                "weibull": "Адаптация П2 Агамирова; report/sources/teacher-audit/agamirov-p2-code.py.txt",
            },
            "warnings": list(self.warnings),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "scipy": scipy.__version__,
                         "matplotlib": matplotlib.__version__},
        }

    def summary_text(self) -> str:
        """Вернуть русскую сводку без ранжирования методов и неподтверждённых ДИ."""
        values = self.summary()
        lines = [self.title, f"Вход: {self.source}", f"SHA-256: {self.source_sha256}",
                 f"n={values['n']}; событий: {values['n_events']}; цензурирований: {values['n_censored']}",
                 f"Горизонт: {values['horizon']:g}; единицы: {self.time_unit}",
                 f"Границы LT: {self.lt.edges.tolist()}",
                 f"Weibull: {self.weibull.status}; {self.weibull.message}"]
        if self.weibull.status == "ok":
            lines.append(f"Форма: {self.weibull.shape:.10g}; масштаб: {self.weibull.scale:.10g}; log L: {self.weibull.log_likelihood:.10g}")
        lines.append("Ограничения:")
        lines.extend(f"- {note}" for note in self.warnings)
        return "\n".join(lines) + "\n"


def compare_csv(
    path: str | Path, *, edges: ArrayLike,
    time_unit: str = "условные единицы", title: str = "Сравнение оценок выживания",
    grid_note: str = "Явно заданная сетка LT; её предметное обоснование необходимо указывать отдельно.",
    rtol: float = 1e-10, max_iter: int = 200,
) -> ComparisonResult:
    """Построить четыре оценки без записи файлов; сетка обязательна.

    Общий горизонт — max(time), валидация сетки делегирована LT.
    Неуспех Weibull сохраняется, остальные методы продолжают сравнение.
    """
    for value, label in ((time_unit, "Единицы времени"), (title, "Заголовок"), (grid_note, "Описание сетки")):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label}: нужна непустая строка.")
    source = Path(path).resolve()
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    data = load_csv(source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise OSError("Входной файл изменился во время чтения; повторите расчёт.")
    lt = actuarial_life_table(data.times, data.censor_flags, edges=edges)
    km = kaplan_meier_estimator(data.times, data.censor_flags)
    na = nelson_aalen_estimator(data.times, data.censor_flags)
    fit = fit_weibull_mle(data.times, data.censor_flags, rtol=rtol, max_iter=max_iter)
    return ComparisonResult(source, source_hash, km, na, lt, fit, time_unit, title, grid_note)


def comparison_figure(result: ComparisonResult) -> Figure:
    """Нарисовать точные ступени KM/NA, узлы LT и модель до общего горизонта."""
    figure = Figure(figsize=(10, 7), dpi=150)
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    for estimate, label, color, gid in (
        (result.km, "Каплан–Мейер", "C0", "km"),
        (result.na, "exp(−Нельсон–Аален)", "C1", "na"),
    ):
        times, survival = estimate.step_curve()
        line, = axes.step(times, survival, where="post", label=label, color=color)
        line.set_gid(gid)
    lt_line, = axes.plot(result.lt.edges, np.concatenate(([1.], result.lt.survival)),
                         linestyle="None", marker="o", color="C2", markersize=5,
                         label="Таблицы жизни: только узлы")
    lt_line.set_gid("lt_nodes")
    data = result.km.data
    censor_times = data.times[data.censor_flags == 1]
    positions = np.searchsorted(result.km.failure_times, censor_times, side="right")
    censor_line, = axes.plot(censor_times, np.concatenate(([1.], result.km.survival))[positions],
                            linestyle="None", marker="+", color="C0", label="Цензурирование (на KM)")
    censor_line.set_gid("censoring")
    if result.weibull.status == "ok":
        times = np.linspace(0, data.observation_end, 501)
        line, = axes.plot(times, result.weibull.survival_at(times), color="C3", label="Вейбулл: цензурированный ММП")
        line.set_gid("weibull")
    axes.set_title(f"{result.title}\nn={data.n}; интервалов LT: {result.lt.survival.size}; только точечные оценки")
    axes.set_xlabel(f"Время ({result.time_unit})")
    axes.set_ylabel("Вероятность выживания S(t)")
    axes.set_xlim(0, data.observation_end)
    axes.set_ylim(-.03, 1.05)
    axes.grid(alpha=.25)
    axes.legend(loc="best")
    notes = ["LT показана только в узлах; соединяющая линия и внутриинтервальная оценка не заданы.",
             "Общий горизонт — конец наблюдения. Различие кривых не означает ошибку; ДИ не показаны.",
             "Сетка LT требует обоснования; поправка N−C/2 приближённа."]
    if result.weibull.status != "ok":
        notes.append(f"Вейбулл не построен: {result.weibull.status}. Причина сохранена в сводке.")
    figure.subplots_adjust(left=.1, right=.97, top=.88, bottom=.21)
    figure.text(.02, .02, "\n".join(notes), fontsize=8, va="bottom")
    return figure


def save_comparison(
    result: ComparisonResult, run_name: str,
    output_dir: str | Path = "out", figures_dir: str | Path = "figures",
) -> dict[str, Path]:
    """Сохранить новый запуск; конфликт путей и ошибки не портят прежние файлы."""
    if not isinstance(run_name, str) or not re.fullmatch(r"[a-zA-Zа-яА-ЯёЁ0-9][a-zA-Zа-яА-ЯёЁ0-9_-]*", run_name):
        raise ValueError("Имя запуска: буквы, цифры, дефис, подчёркивание; первый символ — буква или цифра.")
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update(f"{prefix}{index}" for prefix in ("COM", "LPT") for index in range(1, 10))
    if run_name.upper() in reserved:
        raise ValueError("Имя запуска зарезервировано в Windows.")
    table_dir = Path(output_dir).resolve() / run_name
    plot_dir = Path(figures_dir).resolve() / run_name
    if table_dir.is_relative_to(plot_dir) or plot_dir.is_relative_to(table_dir):
        raise ValueError("Каталоги таблиц и графиков должны быть раздельными и не вложенными.")
    for directory in (table_dir, plot_dir):
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(f"Каталог уже существует: {directory}. Перезапись запрещена.")
    paths = {name: table_dir / filename for name, filename in (
        ("table", "comparison.csv"), ("life_table", "life_table.csv"),
        ("km", "kaplan_meier.csv"), ("na", "nelson_aalen.csv"),
        ("summary_json", "summary.json"), ("summary_text", "summary.txt"))}
    paths["figure"] = plot_dir / "comparison.png"
    created: list[Path] = []
    figure = None
    try:
        for directory in (table_dir, plot_dir):
            directory.mkdir(parents=True, exist_ok=False)
            created.append(directory)
        frames = {"table": result.to_frame(), "life_table": result.lt.to_frame(),
                  "km": pd.DataFrame({
                      "time": result.km.failure_times, "n_risk": result.km.n_risk,
                      "n_events": result.km.n_failures, "survival": result.km.survival}),
                  "na": result.na.to_frame()}
        for name, frame in frames.items():
            frame.to_csv(paths[name], index=False, encoding="utf-8-sig", na_rep="")
        summary = result.summary()
        summary["implementation_sha256"] = {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("comparison.py", "data.py", "kaplan_meier.py", "nelson_aalen.py", "life_table.py", "parametric.py")}
        paths["summary_json"].write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        paths["summary_text"].write_text(result.summary_text(), encoding="utf-8")
        figure = comparison_figure(result)
        figure.savefig(paths["figure"], format="png", dpi=150,
                       metadata={"Software": "Курсовая: сравнение оценок выживания"})
    except Exception:
        for directory in reversed(created):
            shutil.rmtree(directory)
        raise
    finally:
        if figure is not None:
            figure.clear()
    return paths


def main(argv: list[str] | None = None) -> int:
    """Запустить отдельное сравнение, не меняя CLI основного KM-анализа."""
    parser = argparse.ArgumentParser(description="Сравнение KM, exp(−NA), LT и Вейбулла.", add_help=False)
    parser.add_argument("-h", "--help", action="help", help="Показать справку.")
    parser.add_argument("input_csv", type=Path, help="CSV time,censored; 0 — событие, 1 — цензурирование.")
    grid = parser.add_mutually_exclusive_group(required=True)
    grid.add_argument("--edges", type=float, nargs="+", help="Явные границы LT от 0 до max(time).")
    grid.add_argument("--intervals", type=int, help="Число равных интервалов: рабочая чувствительность, не предметное обоснование.")
    parser.add_argument("--run-name", required=True, help="Новое имя запуска, без перезаписи.")
    parser.add_argument("--time-unit", default="условные единицы", help="Единицы времени.")
    parser.add_argument("--title", default="Сравнение оценок выживания", help="Заголовок.")
    parser.add_argument("--output-dir", type=Path, default=Path("out"), help="Каталог таблиц/сводок.")
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"), help="Каталог графиков.")
    args = parser.parse_args(argv)
    try:
        edges = args.edges
        note = "Явно заданная сетка LT; предметное обоснование указывается отдельно."
        if args.intervals is not None:
            if args.intervals < 1:
                raise ValueError("Число интервалов должно быть положительным.")
            data = load_csv(args.input_csv)
            edges = np.linspace(0, data.observation_end, args.intervals + 1)
            note = "Равные по ширине интервалы: рабочая чувствительность к группировке, не окончательная предметная сетка."
        result = compare_csv(args.input_csv, edges=edges, time_unit=args.time_unit, title=args.title, grid_note=note)
        paths = save_comparison(result, args.run_name, args.output_dir, args.figures_dir)
    except (ValueError, OSError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    print(result.summary_text(), end="")
    for name, path in paths.items():
        print(f"Файл ({name}): {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
