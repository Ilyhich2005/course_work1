"""Проверки происхождения, отбора группы и преобразования реальных наблюдений."""

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from src.data import load_csv
from src.prepare_real_data import convert_source, main, prepare_dataset


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "report" / "sources"


@pytest.mark.parametrize("dataset,filename,n,events", [
    ("genfan", "genfan-candidate.csv", 70, 12),
    ("tongue_diploid", "tongue-candidate.csv", 28, 22),
])
def test_conversion_preserves_selected_pairs(dataset, filename, n, events):
    """Сохранить все выбранные пары, инвертируя только индикатор события."""
    source = (SOURCES / filename).read_bytes()
    data = convert_source(dataset, source)
    rows = list(csv.DictReader(io.StringIO(source.decode("utf-8"))))
    expected = []
    for row in rows:
        if dataset == "genfan":
            expected.append((float(row["hours"]), 1 - int(row["status"])))
        elif row["type"] == "2":
            expected.append((float(row["time"]), 1 - int(row["delta"])))
    expected.sort(key=lambda pair: pair[0])
    assert data.n == n
    assert int(np.count_nonzero(data.censor_flags == 0)) == events
    assert list(zip(data.times, data.censor_flags)) == expected


@pytest.mark.parametrize("dataset", ["genfan", "tongue_diploid"])
def test_prepared_project_data_match_raw_and_metadata(dataset):
    """Хранимые в проекте CSV и паспорта соответствуют исходникам и преобразованию."""
    folder = ROOT / "data" / "real" / dataset
    raw = (folder / "raw" / "source.csv").read_bytes()
    prepared = load_csv(folder / "observations.csv")
    expected = convert_source(dataset, raw)
    assert_array_equal(prepared.times, expected.times)
    assert_array_equal(prepared.censor_flags, expected.censor_flags)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["raw_sha256"] == hashlib.sha256(raw).hexdigest()
    assert metadata["observations_sha256"] == hashlib.sha256((folder / "observations.csv").read_bytes()).hexdigest()


def test_fan_times_are_not_rounded():
    """Не скрывать исходные следы двоичного представления времени округлением."""
    data = convert_source("genfan", (SOURCES / "genfan-candidate.csv").read_bytes())
    assert data.times[1] == float("459.99999999999994")
    assert data.times[1] != 460.0


def test_tongue_ties_keep_events_and_censoring():
    """После отбора группы сохранить совпадение событий и цензурирования."""
    data = convert_source("tongue_diploid", (SOURCES / "tongue-candidate.csv").read_bytes())
    assert_array_equal(data.censor_flags[data.times == 8], [0, 1])
    assert_array_equal(data.censor_flags[data.times == 104], [0, 0, 1])


@pytest.mark.parametrize("old,new", [
    ("rownames,hours,status", "rownames,time,status"),
    ("1,450,1", "1,450,2"),
    ("1,450,1", "1,450,1.0"),
    ("1,450,1", "1,nan,1"),
    ("1,450,1", "1,-450,1"),
    ("1,450,1", "1,450"),
    ("1,450,1", "1,450,1,extra"),
    ("2,459.99999999999994,0", "1,459.99999999999994,0"),
    ("1,450,1\n", ""),
    ("1,450,1", "1,450,0"),
])
def test_reject_changed_source_schema_and_counts(old, new):
    """Отклонить неверную схему, статусы, времена, идентификаторы и размеры."""
    text = (SOURCES / "genfan-candidate.csv").read_text(encoding="utf-8")
    assert old in text
    with pytest.raises(ValueError):
        convert_source("genfan", text.replace(old, new, 1).encode("utf-8"))


def test_unselected_tongue_rows_are_validated():
    """Ошибка в другой группе не должна незаметно исчезать при отборе type=2."""
    text = (SOURCES / "tongue-candidate.csv").read_text(encoding="utf-8")
    for replacement in ["1,1,nan,1", "1,3,1,1", "1,1,1,2"]:
        with pytest.raises(ValueError):
            convert_source("tongue_diploid", text.replace("1,1,1,1", replacement, 1).encode())


@pytest.mark.parametrize("dataset,source", [("unknown", b""), ("genfan", b"\xff"), ("genfan", b"")])
def test_reject_unknown_dataset_and_invalid_encoding(dataset, source):
    """Не угадывать набор и не принимать повреждённый или пустой исходник."""
    with pytest.raises(ValueError):
        convert_source(dataset, source)


def test_saved_files_are_reproducible_and_protected(tmp_path):
    """Сохранить исходные байты, проверяемый паспорт и воспроизводимый CSV."""
    source = SOURCES / "genfan-candidate.csv"
    first = prepare_dataset("genfan", source, tmp_path / "first")
    second = prepare_dataset("genfan", source, tmp_path / "second")
    assert first.read_bytes() == second.read_bytes()
    assert (first.parent / "raw" / "source.csv").read_bytes() == source.read_bytes()
    metadata = json.loads((first.parent / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["raw_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert metadata["observations_sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert metadata["n"] == 70
    assert metadata["n_events"] == 12
    assert metadata["n_censored"] == 58
    assert metadata["censoring_fraction"] == pytest.approx(58 / 70)
    assert (first.parent / "metadata.json").read_bytes() == (second.parent / "metadata.json").read_bytes()
    assert_array_equal(load_csv(first).censor_flags, convert_source("genfan", source.read_bytes()).censor_flags)
    original = first.read_bytes()
    with pytest.raises(FileExistsError):
        prepare_dataset("genfan", source, first.parent)
    assert first.read_bytes() == original


def test_invalid_source_does_not_create_destination(tmp_path):
    """Проверить данные до создания каталога результатов."""
    source = tmp_path / "bad.csv"
    source.write_bytes(b"bad")
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        prepare_dataset("genfan", source, output)
    assert not output.exists()


def test_failed_save_removes_only_new_directory(tmp_path, monkeypatch):
    """При ошибке паспорта удалить частичный новый набор, не затрагивая соседей."""
    neighbor = tmp_path / "keep.txt"
    neighbor.write_text("сохранить", encoding="utf-8")

    def fail(*args, **kwargs):
        """Имитировать отказ сериализации паспорта."""
        raise OSError("Нет места")

    monkeypatch.setattr("src.prepare_real_data.json.dumps", fail)
    with pytest.raises(OSError):
        prepare_dataset("genfan", SOURCES / "genfan-candidate.csv", tmp_path / "partial")
    assert not (tmp_path / "partial").exists()
    assert neighbor.read_text(encoding="utf-8") == "сохранить"


def test_prepare_command(tmp_path, capsys):
    """Команда готовит выбранную группу и отказывает при повторном запуске."""
    args = ["tongue_diploid", str(SOURCES / "tongue-candidate.csv"), str(tmp_path / "tongue")]
    assert main(args) == 0
    assert "Подготовлены реальные данные" in capsys.readouterr().out
    assert load_csv(tmp_path / "tongue" / "observations.csv").n == 28
    assert main(args) == 2
    assert "Ошибка подготовки" in capsys.readouterr().err
