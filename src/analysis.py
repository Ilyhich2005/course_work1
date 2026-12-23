"""Анализ CSV и сохранение таблицы, сводки и PNG без перезаписи запусков."""

from dataclasses import dataclass
import json
from numbers import Real
from pathlib import Path
import re
import shutil

import numpy as np

from .calculation_table import calculation_table, observation_table
from .characteristics import ReliabilitySummary, reliability_summary
from .data import load_csv
from .kaplan_meier import kaplan_meier_estimator
from .plotting import survival_figure
from .uncertainty import ConfidenceIntervalResult, confidence_intervals


@dataclass(frozen=True)
class AnalysisResult:
    """Результат анализа с исходным файлом, обозначениями и характеристиками."""

    source: Path
    intervals: ConfidenceIntervalResult
    reliability: ReliabilitySummary
    time_unit: str
    title: str

    def summary(self) -> dict:
        """Подготовить JSON-совместимую сводку; недоступная медиана — None."""
        data = self.intervals.estimate.data
        failures = int(np.count_nonzero(data.censor_flags == 0))
        censored = data.n - failures
        available = self.intervals.status.count("ok")
        return {
            "format_version": 1,
            "input_file": str(self.source),
            "title": self.title,
            "time_unit": self.time_unit,
            "n": data.n,
            "n_failures": failures,
            "n_censored": censored,
            "censoring_fraction": censored / data.n,
            "observation_end": data.observation_end,
            "requested_method": self.intervals.requested_method,
            "method": self.intervals.method,
            "confidence_level": self.intervals.confidence_level,
            "df": self.intervals.df,
            "quantile": self.intervals.quantile,
            "median": self.reliability.median,
            "median_status": self.reliability.median_status,
            "rmst": self.reliability.rmst,
            "tau": self.reliability.tau,
            "interval_available_count": available,
            "interval_unavailable_count": len(self.intervals.status) - available,
            "warnings": list(self.intervals.warnings),
        }

    def summary_text(self) -> str:
        """Вернуть русскую текстовую сводку с методическими предупреждениями."""
        values = self.summary()
        median = self.reliability.median
        median_text = f"{median:g}" if median is not None else self.reliability.median_status
        lines = [
            self.title,
            f"Исходный файл: {self.source}",
            f"Единицы времени: {self.time_unit}",
            f"Размер выборки: {values['n']}",
            f"Отказов: {values['n_failures']}; цензурирований: {values['n_censored']}",
            f"Доля цензурирования: {values['censoring_fraction']:.2%}",
            f"Конец наблюдения: {values['observation_end']:g}",
            f"Метод ДИ: {self.intervals.method} (запрошен {self.intervals.requested_method})",
            f"Доверительная вероятность: {self.intervals.confidence_level:.2%}",
            f"Степени свободы: {self.intervals.df if self.intervals.df is not None else 'не применяются'}",
            f"Медиана: {median_text}",
            f"RMST: {self.reliability.rmst:g}; горизонт tau: {self.reliability.tau:g}",
            f"Доступных интервалов в моменты отказов: {values['interval_available_count']}",
            f"Недоступных интервалов в моменты отказов: {values['interval_unavailable_count']}",
            "Предполагается независимое/неинформативное правое цензурирование.",
            "Пояснения:",
        ]
        lines.extend(f"- {message}" for message in self.intervals.warnings)
        return "\n".join(lines) + "\n"


def analyze_csv(
    path: str | Path,
    confidence_level: float = 0.95,
    method: str = "auto",
    tau: float | None = None,
    time_unit: str = "условные единицы",
    title: str = "Оценка Каплана–Мейера",
) -> AnalysisResult:
    """Выполнить весь расчёт без записи файлов, проверив параметры до сохранения."""
    if (
        isinstance(confidence_level, bool) or not isinstance(confidence_level, Real)
        or not np.isfinite(confidence_level) or not 0 < confidence_level < 1
    ):
        raise ValueError("Доверительная вероятность должна быть конечным числом строго между 0 и 1.")
    if not isinstance(time_unit, str) or not time_unit.strip():
        raise ValueError("Единицы времени должны быть непустой строкой.")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Заголовок должен быть непустой строкой.")
    source = Path(path).resolve()
    data = load_csv(source)
    estimate = kaplan_meier_estimator(data.times, data.censor_flags)
    intervals = confidence_intervals(estimate, alpha=1.0 - float(confidence_level), method=method)
    reliability = reliability_summary(estimate, tau)
    return AnalysisResult(source, intervals, reliability, time_unit, title)


def default_run_name(source: Path) -> str:
    """Получить переносимое имя запуска из имени CSV без пути и расширения."""
    name = re.sub(r"[^a-zA-Zа-яА-ЯёЁ0-9_-]", "_", source.stem).strip("_-")
    return name or "analysis"


def save_analysis(
    result: AnalysisResult,
    run_name: str,
    output_dir: str | Path = "out",
    figures_dir: str | Path = "figures",
) -> dict[str, Path]:
    """Создать новый запуск: прежние файлы и две отдельные объясняющие таблицы.

    table.csv и формат summary.json сохраняются без изменения; calculation.csv
    раскрывает факторы в моменты событий, observations.csv — движение риска.

    Существующие каталоги не изменяются даже при конфликте только одного
    из путей. Если запись не удалась, удаляются только каталоги этого вызова.
    Повторный расчёт сохраняется с другим run_name; скрытой перезаписи нет.
    """
    if not isinstance(run_name, str) or not re.fullmatch(r"[a-zA-Zа-яА-ЯёЁ0-9][a-zA-Zа-яА-ЯёЁ0-9_-]*", run_name):
        raise ValueError("Имя запуска: буквы, цифры, дефис и подчёркивание; первый символ — буква или цифра.")
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update(f"{prefix}{index}" for prefix in ("COM", "LPT") for index in range(1, 10))
    if run_name.upper() in reserved:
        raise ValueError("Имя запуска зарезервировано в Windows; выберите другое имя.")
    table_dir = Path(output_dir).resolve() / run_name
    plot_dir = Path(figures_dir).resolve() / run_name
    if table_dir.is_relative_to(plot_dir) or plot_dir.is_relative_to(table_dir):
        raise ValueError("Каталоги таблиц и графиков запуска должны быть раздельными и не вложенными друг в друга.")
    for directory in (table_dir, plot_dir):
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(f"Каталог уже существует: {directory}. Укажите другое --run-name; перезапись запрещена.")
    paths = {
        "table": table_dir / "table.csv",
        "calculation": table_dir / "calculation.csv",
        "observations": table_dir / "observations.csv",
        "summary_json": table_dir / "summary.json",
        "summary_text": table_dir / "summary.txt",
        "figure": plot_dir / "survival.png",
    }
    created: list[Path] = []
    figure = None
    try:
        for directory in (table_dir, plot_dir):
            directory.mkdir(parents=True, exist_ok=False)
            created.append(directory)
        # В CSV отсутствующие границы оставляем пустыми, а причину — в статусе.
        result.intervals.to_frame().to_csv(paths["table"], index=False, encoding="utf-8-sig", na_rep="")
        estimate = result.intervals.estimate
        calculation_table(estimate).to_csv(paths["calculation"], index=False, encoding="utf-8-sig", na_rep="")
        observation_table(estimate).to_csv(paths["observations"], index=False, encoding="utf-8-sig", na_rep="")
        paths["summary_json"].write_text(
            json.dumps(result.summary(), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        paths["summary_text"].write_text(result.summary_text(), encoding="utf-8")
        figure = survival_figure(result.intervals, result.time_unit, result.title)
        figure.savefig(paths["figure"], format="png", dpi=150, metadata={"Software": "Курсовая: Каплан–Мейер"})
    except Exception:
        for directory in reversed(created):
            shutil.rmtree(directory)
        raise
    finally:
        if figure is not None:
            figure.clear()
    return paths
