"""Загрузка и проверка наблюдений: 0 — отказ, 1 — цензурирование."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class SurvivalData:
    """Проверенные наблюдения, отсортированные по времени с сохранением пар."""

    times: NDArray[np.float64]
    censor_flags: NDArray[np.int64]

    def __init__(self, times: ArrayLike, censor_flags: ArrayLike) -> None:
        """Проверить одномерные массивы и сохранить независимые копии только для чтения."""
        try:
            raw_times = np.asarray(times)
            raw_flags = np.asarray(censor_flags)
            if np.iscomplexobj(raw_times) or np.iscomplexobj(raw_flags):
                raise ValueError("Комплексные значения недопустимы.")
            time_values = np.asarray(raw_times, dtype=np.float64)
            flag_values = np.asarray(raw_flags, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Времена и статусы должны быть вещественными числами.") from error

        if time_values.ndim != 1 or flag_values.ndim != 1:
            raise ValueError("Времена и статусы должны быть одномерными массивами.")
        if time_values.size != flag_values.size:
            raise ValueError("Длины массивов времён и статусов должны совпадать.")
        if time_values.size == 0:
            raise ValueError("Данные не должны быть пустыми.")
        if not np.all(np.isfinite(time_values)) or np.any(time_values <= 0):
            raise ValueError("Времена должны быть конечными и положительными, без пропусков.")
        if not np.all(np.isin(flag_values, [0, 1])):
            raise ValueError("Статусы должны быть строго 0 (отказ) или 1 (цензурирование), без пропусков.")

        order = np.argsort(time_values, kind="stable")
        sorted_times = time_values[order].copy()
        sorted_flags = flag_values[order].astype(np.int64)
        sorted_times.setflags(write=False)
        sorted_flags.setflags(write=False)
        object.__setattr__(self, "times", sorted_times)
        object.__setattr__(self, "censor_flags", sorted_flags)

    @property
    def n(self) -> int:
        """Вернуть исходный размер выборки, включая цензурированные объекты."""
        return self.times.size

    @property
    def observation_end(self) -> float:
        """Вернуть максимальное время наблюдения, а не последнего отказа."""
        return float(self.times[-1])


def load_csv(path: str | Path) -> SurvivalData:
    """Прочитать UTF-8 CSV с ровно двумя столбцами time,censored (порядок произвольный).

    BOM допускается. Пустые строки и неполные/лишние поля отклоняются;
    файловые ошибки сохраняют стандартный тип OSError.
    """
    times: list[float] = []
    censor_flags: list[float] = []
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, None)
            if header is None or len(header) != 2 or set(header) != {"time", "censored"}:
                raise ValueError("CSV должен содержать столбцы time,censored без повторов и лишних столбцов.")
            time_index = header.index("time")
            flag_index = header.index("censored")
            for row in reader:
                if len(row) != 2:
                    raise ValueError(f"Строка CSV {reader.line_num}: требуется ровно два поля.")
                try:
                    times.append(float(row[time_index]))
                    censor_flags.append(float(row[flag_index]))
                except ValueError as error:
                    raise ValueError(f"Строка CSV {reader.line_num}: нужны числа без пропусков.") from error
    except (csv.Error, UnicodeError) as error:
        raise ValueError("Не удалось прочитать CSV: проверьте формат и кодировку UTF-8.") from error
    return SurvivalData(times, censor_flags)
