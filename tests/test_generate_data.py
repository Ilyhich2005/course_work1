"""Проверки воспроизводимости и корректного механизма модельного цензурирования."""

import json

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from src.data import load_csv
from src.generate_data import main, save_sample, simulate_sample


ATOL = 1e-12


def test_model_observation_rule_and_reproducibility():
    """Пары наблюдений равны min(T,C), статусы определяются сравнением T и C."""
    sample = simulate_sample()
    repeated = simulate_sample()
    times = np.minimum(sample.failure_times, sample.censoring_times)
    flags = (sample.failure_times > sample.censoring_times).astype(np.int64)
    order = np.argsort(times, kind="stable")
    assert_array_equal(sample.data.times, times[order])
    assert_array_equal(sample.data.censor_flags, flags[order])
    assert_array_equal(sample.data.times, repeated.data.times)
    assert_array_equal(sample.failure_times, repeated.failure_times)
    assert_array_equal(sample.censoring_times, repeated.censoring_times)
    assert not np.array_equal(sample.failure_times, sample.censoring_times)
    assert not np.array_equal(sample.data.times, simulate_sample(seed=43).data.times)
    assert 0 < np.mean(flags) < 1
    metadata = sample.metadata()
    assert metadata["seed"] == 42
    assert metadata["n"] == 50
    assert metadata["independent_censoring"] is True
    assert metadata["censoring_fraction"] == pytest.approx(np.mean(flags), abs=ATOL, rel=0)
    assert "Модельные" in metadata["kind"]


def test_model_saved_files(tmp_path):
    """CSV читается общим загрузчиком, скрытые времена и параметры сохраняются рядом."""
    sample = simulate_sample(n=10, seed=7, failure_scale=5, censoring_scale=8)
    path = save_sample(sample, tmp_path / "model")
    data = load_csv(path)
    assert_allclose(data.times, sample.data.times, atol=ATOL, rtol=0)
    assert_array_equal(data.censor_flags, sample.data.censor_flags)
    latent = pd.read_csv(path.parent / "latent.csv")
    assert_allclose(latent["time"], np.minimum(latent["T"], latent["C"]), atol=ATOL, rtol=0)
    assert_array_equal(latent["censored"], (latent["T"] > latent["C"]).astype(int))
    metadata = json.loads((path.parent / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["failure_scale"] == 5
    assert metadata["censoring_scale"] == 8
    with pytest.raises(FileExistsError):
        save_sample(sample, path.parent)
    assert_allclose(load_csv(path).times, sample.data.times, atol=ATOL, rtol=0)


@pytest.mark.parametrize("parameters", [
    {"n": 0}, {"n": -1}, {"n": 2.5}, {"n": True},
    {"seed": -1}, {"seed": 1.5}, {"seed": True},
    {"failure_scale": 0}, {"failure_scale": -1}, {"failure_scale": np.nan},
    {"censoring_scale": np.inf}, {"censoring_scale": "14"}, {"censoring_scale": True},
])
def test_invalid_model_parameters(parameters):
    """Отклонить некорректные параметры до генерации случайных величин."""
    with pytest.raises(ValueError):
        simulate_sample(**parameters)


def test_generator_command(tmp_path, capsys):
    """Команда создаёт набор и явно отказывает при повторном сохранении."""
    options = ["--output-dir", str(tmp_path / "model"), "--n", "12", "--seed", "11"]
    assert main(options) == 0
    assert "Модельные данные" in capsys.readouterr().out
    assert main(options) == 2
    assert "уже существует" in capsys.readouterr().err
    assert load_csv(tmp_path / "model" / "observations.csv").n == 12
