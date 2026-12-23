"""Проверка окружения, а не корректности будущего алгоритма Каплана–Мейера."""

from io import StringIO

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats


def test_numerical_dependencies():
    """Проверяет чтение CSV, работу массивов и вычисление квантилей SciPy."""
    table = pd.read_csv(StringIO("time,censored\n1,0\n2,1\n"))
    assert table["censored"].tolist() == [0, 1]
    assert np.sum(table["time"].to_numpy()) == 3
    assert stats.norm.ppf(0.975) == pytest.approx(1.959963984540054)
    assert stats.t.ppf(0.975, df=4) == pytest.approx(2.7764451051977987)


def test_save_plot_without_display(tmp_path):
    """Проверяет сохранение PNG в WSL без графического интерфейса."""
    figure, axes = plt.subplots()
    try:
        axes.step([0, 1, 2], [1, 0.8, 0.6], where="post")
        axes.set_xlabel("Время")
        axes.set_ylabel("Вероятность безотказной работы")
        output_path = tmp_path / "проверка_окружения.png"
        figure.savefig(output_path)
        assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        plt.close(figure)
