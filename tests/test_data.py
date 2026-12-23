"""Проверки общей валидации и загрузки CSV."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from src.data import SurvivalData, load_csv


@pytest.mark.parametrize(
    "times,flags,message",
    [
        ([], [], "пустыми"),
        ([1, 2], [0], "Длины"),
        ([[1, 2]], [[0, 1]], "одномерными"),
        (1, 0, "одномерными"),
        ([0], [0], "положительными"),
        ([-1], [0], "положительными"),
        ([np.nan], [0], "конечными"),
        ([np.inf], [0], "конечными"),
        ([-np.inf], [0], "конечными"),
        ([None], [0], "пропусков"),
        ([1], [np.nan], "Статусы"),
        ([1], [np.inf], "Статусы"),
        ([1], [-1], "Статусы"),
        ([1], [2], "Статусы"),
        ([1], [0.5], "Статусы"),
        (["ошибка"], [0], "числами"),
        ([1 + 2j], [0], "числами"),
    ],
)
def test_invalid_observations(times, flags, message):
    """Отклонить некорректные входы до начала расчёта."""
    with pytest.raises(ValueError, match=message):
        SurvivalData(times, flags)


def test_sorting_and_input_copies():
    """Сортировка сохраняет пары и не изменяет переданные массивы."""
    times = np.array([3.0, 1.0, 1.0, 2.0])
    flags = np.array([1, 1, 0, 0])
    data = SurvivalData(times, flags)
    assert_array_equal(data.times, [1, 1, 2, 3])
    assert_array_equal(data.censor_flags, [1, 0, 0, 1])
    assert_array_equal(times, [3, 1, 1, 2])
    assert_array_equal(flags, [1, 1, 0, 0])
    times[:] = 100
    flags[:] = 1
    assert_array_equal(data.times, [1, 1, 2, 3])
    assert_array_equal(data.censor_flags, [1, 0, 0, 1])
    assert data.n == 4
    assert data.observation_end == 3
    with pytest.raises(ValueError):
        data.times[0] = 10


@pytest.mark.parametrize("header,row", [("time,censored", "3,1\n1,0"), ("censored,time", "1,3\n0,1")])
def test_load_valid_csv(tmp_path: Path, header: str, row: str):
    """Прочитать UTF-8 с BOM и оба порядка обязательных столбцов."""
    path = tmp_path / "наблюдения.csv"
    path.write_text(header + "\n" + row + "\n", encoding="utf-8-sig")
    data = load_csv(path)
    assert_array_equal(data.times, [1, 3])
    assert_array_equal(data.censor_flags, [0, 1])


@pytest.mark.parametrize(
    "content",
    [
        "", "time,censored\n", "time,event\n1,0\n",
        "time,time\n1,0\n", "time,censored,extra\n1,0,2\n",
        "time,censored\n1\n", "time,censored\n1,0,2\n",
        "time,censored\n,0\n", "time,censored\n1,\n",
        "time,censored\n\n", "time,censored\nтекст,0\n",
        "time,censored\nnan,0\n", "time,censored\ninf,0\n",
        "time,censored\n0,0\n", "time,censored\n1,0.5\n",
        'time,censored\n"1,0\n',
    ],
)
def test_reject_invalid_csv(tmp_path: Path, content: str):
    """Отклонить повреждённые CSV, пропуски и недопустимые значения."""
    path = tmp_path / "invalid.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_csv(path)


def test_missing_file(tmp_path: Path):
    """Отсутствующий файл не маскируется под ошибку статистических данных."""
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "missing.csv")
