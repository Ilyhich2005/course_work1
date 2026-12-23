"""Ступенчатая кривая и поточечные интервалы без графического интерфейса."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .uncertainty import ConfidenceIntervalResult


def survival_figure(
    intervals: ConfidenceIntervalResult,
    time_unit: str = "условные единицы",
    title: str = "Оценка Каплана–Мейера",
) -> Figure:
    """Построить S(t), цензурирование и ДИ только на доступных участках.

    Граница в момент отказа действует до следующего отказа или конца
    наблюдения. Каждая последовательность доступных строк рисуется отдельно:
    недоступный участок не соединяется линией и не закрашивается.
    """
    if not isinstance(time_unit, str) or not time_unit.strip():
        raise ValueError("Единицы времени должны быть непустой строкой.")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Заголовок графика должен быть непустой строкой.")
    estimate = intervals.estimate
    figure = Figure(figsize=(9, 6), dpi=150)
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    curve_times, curve_survival = estimate.step_curve()
    line, = axes.step(curve_times, curve_survival, where="post", label="Оценка S(t)", color="C0")
    line.set_gid("survival")

    censor_times = estimate.data.times[estimate.data.censor_flags == 1]
    # side='right' ставит маркер на S(t) после отказов в тот же момент.
    positions = np.searchsorted(estimate.failure_times, censor_times, side="right")
    censor_survival = np.concatenate(([1.0], estimate.survival))[positions]
    markers, = axes.plot(censor_times, censor_survival, "+", color="C0", markersize=8, label="Цензурирование")
    markers.set_gid("censoring")

    available = np.array([code == "ok" for code in intervals.status], dtype=bool)
    available &= np.isfinite(intervals.lower) & np.isfinite(intervals.upper)
    index = 0
    first_segment = True
    while index < available.size:
        if not available[index]:
            index += 1
            continue
        start = index
        while index + 1 < available.size and available[index + 1]:
            index += 1
        end = index
        right_time = (
            float(estimate.failure_times[end + 1])
            if end + 1 < available.size else estimate.data.observation_end
        )
        times = np.append(estimate.failure_times[start:end + 1], right_time)
        lower = np.append(intervals.lower[start:end + 1], intervals.lower[end])
        upper = np.append(intervals.upper[start:end + 1], intervals.upper[end])
        label = f"Поточечные ДИ ({intervals.confidence_level:.1%})" if first_segment else None
        axes.fill_between(times, lower, upper, step="post", alpha=0.18, color="C0", label=label)
        lower_line, = axes.step(times, lower, where="post", color="C0", linestyle="--", linewidth=0.8)
        upper_line, = axes.step(times, upper, where="post", color="C0", linestyle="--", linewidth=0.8)
        lower_line.set_gid("ci_lower")
        upper_line.set_gid("ci_upper")
        # Если доступен только интервал в самом конце наблюдения, у него нет
        # горизонтальной длины: показываем его отдельным вертикальным отрезком.
        if times[0] == times[-1]:
            axes.vlines(times[0], lower[0], upper[0], color="C0", linestyle="--")
        first_segment = False
        index += 1

    details = f"n={intervals.n}; метод ДИ: {intervals.method}"
    if intervals.df is not None:
        details += f"; df={intervals.df}"
    axes.set_title(f"{title}\n{details}")
    axes.set_xlabel(f"Время ({time_unit})")
    axes.set_ylabel("Вероятность выживания S(t)")
    # Небольшое пустое поле справа делает видимым последний скачок на конце
    # наблюдения; сами кривые за пределы наблюдения не продолжаются.
    axes.set_xlim(0, estimate.data.observation_end * 1.04)
    axes.set_ylim(-0.03, 1.05)
    axes.grid(alpha=0.25)
    axes.legend(loc="best")
    notes = ["ДИ приближённые и поточечные, не одновременная полоса."]
    notes.append("При S=0 или S=1 границы ДИ недоступны; отсутствующие участки не соединены.")
    if intervals.method == "student":
        notes.append("Правило Стьюдента (n≤30, df=n−1) — рабочее соглашение до консультации.")
    if not np.any(available):
        notes.append("На этом наборе доступных интервалов нет; показана только оценка S(t).")
    figure.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.26)
    figure.text(0.02, 0.02, "\n".join(notes), fontsize=8, va="bottom")
    return figure
