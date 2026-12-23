"""Проверки сопоставимости сценариев и воспроизводимости опыта для консультации."""

import json

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from src.consultation_experiment import REGIMES, build_comparison, save_comparison
from src.data import load_csv
from src.characteristics import restricted_mean_survival_time


ATOL = 1e-12


@pytest.fixture(scope="module")
def comparison():
    """Построить опыт с фиксированными n=20, seed=42 и tau=5."""
    return build_comparison()


def test_common_latent_times_and_nested_censoring(comparison):
    """Все сценарии имеют общие T и базовые C; цензурирование вложено по объектам."""
    light, moderate, heavy = comparison.samples
    for sample in (moderate, heavy):
        assert_array_equal(sample.failure_times, light.failure_times)
    for (_, _, scale), sample in zip(REGIMES, comparison.samples):
        assert_allclose(sample.censoring_times / scale, light.censoring_times / 40, atol=ATOL, rtol=0)
        assert sample.data.observation_end >= comparison.tau
    light_flags = light.failure_times > light.censoring_times
    moderate_flags = moderate.failure_times > moderate.censoring_times
    heavy_flags = heavy.failure_times > heavy.censoring_times
    assert np.all(light_flags <= moderate_flags)
    assert np.all(moderate_flags <= heavy_flags)
    assert [int(sample.data.censor_flags.sum()) for sample in comparison.samples] == [2, 9, 15]


def test_same_reference_and_rmst_horizon(comparison):
    """Методы сравниваются в одном t, а RMST во всех режимах — до одного tau."""
    table = comparison.table()
    assert len(table) == 9
    assert set(table["reference_time"]) == {2}
    assert set(table["tau"]) == {5}
    for regime, methods in zip(REGIMES, comparison.intervals):
        rows = table[table["regime"] == regime[0]]
        assert set(rows["method"]) == {"student", "normal", "loglog"}
        assert rows["survival_at_reference"].nunique() == 1
        assert rows["n_risk_at_reference"].nunique() == 1
        assert rows["rmst"].nunique() == 1
        expected = restricted_mean_survival_time(methods[0].estimate, 5)
        assert_allclose(rows["rmst"], expected, atol=ATOL, rtol=0)
        student = rows[rows["method"] == "student"].iloc[0]
        normal = rows[rows["method"] == "normal"].iloc[0]
        assert student["df"] == 19
        assert student["lower"] <= normal["lower"]
        assert student["upper"] >= normal["upper"]
    assert_allclose(table["width"], table["upper"] - table["lower"], atol=ATOL, rtol=0)


def test_reproducible_table(comparison):
    """Те же параметры воспроизводят таблицу сравнения без случайных повторений."""
    pd.testing.assert_frame_equal(comparison.table(), build_comparison().table(), check_exact=True)


def test_reference_before_first_failure():
    """При S=1 в выбранном времени интервалы отсутствуют, а не заменяются [1,1]."""
    table = build_comparison(reference_time=1e-6).table()
    assert set(table["interval_status"]) == {"survival_one"}
    assert np.all(table["survival_at_reference"] == 1)
    assert np.all(table["lower"].isna())
    assert np.all(table["upper"].isna())


@pytest.mark.parametrize("parameters", [
    {"tau": 0}, {"tau": None}, {"tau": 1000}, {"tau": np.nan},
    {"reference_time": None}, {"reference_time": 0}, {"reference_time": np.inf}, {"reference_time": 1000},
    {"confidence_level": 0}, {"confidence_level": 1}, {"confidence_level": "0.95"},
])
def test_invalid_comparison_parameters(parameters):
    """Не допускать сравнение при неверных параметрах или за концом наблюдения."""
    with pytest.raises(ValueError):
        build_comparison(**parameters)


def test_save_nine_analyses_and_no_overwrite(tmp_path, comparison):
    """Опыт сохраняет исходные данные и девять анализов, но не трогает существующие."""
    bases = (tmp_path / "data", tmp_path / "out", tmp_path / "figures")
    paths = save_comparison(comparison, "experiment", *bases)
    table = pd.read_csv(paths["table"])
    assert len(table) == 9
    assert paths["figure"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    for code, _, _ in REGIMES:
        assert load_csv(paths["data"] / code / "observations.csv").n == 20
        for method in ("student", "normal", "loglog"):
            assert (bases[1] / "experiment" / f"{code}-{method}" / "summary.json").is_file()
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    assert metadata["shared_failure_times"] is True
    assert metadata["shared_unit_censoring_times"] is True
    assert metadata["tau"] == 5
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises(FileExistsError):
        save_comparison(comparison, "experiment", *bases)
    after = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert before == after


def test_cleanup_on_failure(tmp_path, comparison, monkeypatch):
    """Ошибка анализа очищает только новые каталоги опыта, не соседние файлы."""
    keep = tmp_path / "out" / "keep.txt"
    keep.parent.mkdir()
    keep.write_text("Не изменять", encoding="utf-8")

    def fail_save(*args, **kwargs):
        """Имитировать ошибку после создания исходного модельного CSV."""
        raise OSError("Проверочная ошибка")

    monkeypatch.setattr("src.consultation_experiment.save_analysis", fail_save)
    with pytest.raises(OSError, match="Проверочная"):
        save_comparison(comparison, "new", tmp_path / "data", tmp_path / "out", tmp_path / "figures")
    assert keep.read_text(encoding="utf-8") == "Не изменять"
    assert not (tmp_path / "data" / "new").exists()
    assert not (tmp_path / "out" / "new").exists()
    assert not (tmp_path / "figures" / "new").exists()


@pytest.mark.parametrize("run_name", ["../bad", "", "CON"])
def test_bad_run_name(tmp_path, comparison, run_name):
    """Не допускать выход из каталога результатов и зарезервированные имена."""
    with pytest.raises(ValueError):
        save_comparison(comparison, run_name, tmp_path / "data", tmp_path / "out", tmp_path / "figures")
