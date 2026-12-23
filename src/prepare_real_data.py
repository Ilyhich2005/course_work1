"""Подготовка двух выбранных реальных наборов без сети и изменения исходников."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys

from .data import SurvivalData


@dataclass(frozen=True)
class DatasetSpec:
    """Явные соглашения конкретного источника, без угадывания статусов."""

    header: tuple[str, ...]
    time_column: str
    event_column: str
    source_n: int
    selected_n: int
    events: int
    time_unit: str
    event: str
    source_url: str
    documentation_url: str
    reference: str
    package_license: str
    selection: str


SPECS = {
    "genfan": DatasetSpec(
        ("rownames", "hours", "status"), "hours", "status", 70, 70, 12,
        "часы", "Отказ вентилятора дизельного двигателя",
        "https://vincentarelbundock.github.io/Rdatasets/csv/survival/genfan.csv",
        "https://stat.ethz.ch/R-manual/R-devel/library/survival/html/reliability.html",
        "Meeker and Escobar. Statistical Methods for Reliability Data (1998); ссылка из документации survival.",
        "survival: LGPL (>=2), по DESCRIPTION; отдельные права на первичные данные не установлены.",
        "Все 70 наблюдений; без отбора по времени или статусу.",
    ),
    "tongue_diploid": DatasetSpec(
        ("rownames", "type", "time", "delta"), "time", "delta", 80, 28, 22,
        "недели", "Смерть пациента с опухолью языка; диплоидный ДНК-профиль",
        "https://vincentarelbundock.github.io/Rdatasets/csv/KMsurv/tongue.csv",
        "https://vincentarelbundock.github.io/Rdatasets/doc/KMsurv/tongue.html",
        "Klein and Moeschberger (1997), §1.11; Sickle-Santanello et al., Cytometry 9 (1988), 594–599; ссылки из документации KMsurv.",
        "KMsurv: GPL (>=3), по DESCRIPTION; отдельные права на первичные данные не установлены.",
        "Все наблюдения type=2 (диплоидные опухоли); без дальнейшего отбора.",
    ),
}


def convert_source(dataset: str, source_bytes: bytes) -> SurvivalData:
    """Проверить известную схему, отобрать группу и перевести событие в цензурирование.

    В обоих источниках 1 означает событие: проектный флаг равен 1-event.
    Числа времени сохраняются без округления; проверяются и невыбранные строки.
    Фиксированные размеры и числа событий защищают от случайной замены набора.
    """
    if dataset not in SPECS:
        raise ValueError("Неизвестный набор: выберите genfan или tongue_diploid.")
    spec = SPECS[dataset]
    times: list[float] = []
    flags: list[int] = []
    selected_times: list[float] = []
    selected_flags: list[int] = []
    identifiers: set[str] = set()
    try:
        reader = csv.reader(io.StringIO(source_bytes.decode("utf-8-sig")), strict=True)
        if tuple(next(reader, [])) != spec.header:
            raise ValueError("Столбцы исходного CSV не соответствуют выбранному источнику.")
        for values in reader:
            if len(values) != len(spec.header):
                raise ValueError(f"Строка {reader.line_num}: неверное число полей.")
            row = dict(zip(spec.header, values))
            identifier = row["rownames"]
            if not identifier or identifier in identifiers:
                raise ValueError("Идентификаторы исходных строк должны быть непустыми и уникальными.")
            identifiers.add(identifier)
            if row[spec.event_column] not in ("0", "1"):
                raise ValueError("Индикатор события должен быть строго 0 или 1.")
            if dataset == "tongue_diploid" and row["type"] not in ("1", "2"):
                raise ValueError("Тип опухоли должен быть 1 или 2.")
            time = float(row[spec.time_column])
            flag = 1 - int(row[spec.event_column])
            times.append(time)
            flags.append(flag)
            if dataset == "genfan" or row["type"] == "2":
                selected_times.append(time)
                selected_flags.append(flag)
    except (csv.Error, UnicodeError) as error:
        raise ValueError("Не удалось прочитать исходный CSV в кодировке UTF-8.") from error
    all_data = SurvivalData(times, flags)
    selected = SurvivalData(selected_times, selected_flags)
    if all_data.n != spec.source_n or selected.n != spec.selected_n:
        raise ValueError("Количество наблюдений не соответствует выбранному набору.")
    if selected.n - int(selected.censor_flags.sum()) != spec.events:
        raise ValueError("Количество событий не соответствует выбранному набору.")
    return selected


def prepare_dataset(dataset: str, source: str | Path, output_dir: str | Path) -> Path:
    """Создать raw/source.csv, observations.csv и паспорт metadata.json без перезаписи.

    Преобразование детерминировано и выполняется без сети. Исходные байты
    копируются неизменными. При ошибке записи удаляется только новый каталог.
    """
    source_bytes = Path(source).read_bytes()
    data = convert_source(dataset, source_bytes)
    spec = SPECS[dataset]
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    try:
        (destination / "raw").mkdir()
        (destination / "raw" / "source.csv").write_bytes(source_bytes)
        observations = destination / "observations.csv"
        with observations.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["time", "censored"])
            for time, flag in zip(data.times, data.censor_flags):
                writer.writerow([repr(float(time)), int(flag)])
        metadata = {
            "dataset": dataset,
            "kind": "Опубликованные реальные данные; локальная копия из Rdatasets",
            "source_url": spec.source_url,
            "documentation_url": spec.documentation_url,
            "reference": spec.reference,
            "source_access_date": "2026-11-16",
            "raw_file": "raw/source.csv",
            "raw_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "observations_sha256": hashlib.sha256(observations.read_bytes()).hexdigest(),
            "source_n": spec.source_n,
            "selection": spec.selection,
            "source_event_column": spec.event_column,
            "source_event_coding": "1 — событие, 0 — правое цензурирование",
            "transformation": f"time={spec.time_column}; censored=1-{spec.event_column}; стабильная сортировка по времени без округления",
            "project_coding": "0 — событие (отказ), 1 — правое цензурирование",
            "event": spec.event,
            "time_unit": spec.time_unit,
            "n": data.n,
            "n_events": spec.events,
            "n_censored": data.n - spec.events,
            "censoring_fraction": (data.n - spec.events) / data.n,
            "observation_end": data.observation_end,
            "package_license": spec.package_license,
            "limitations": [
                "Независимость/неинформативность цензурирования принята для расчёта, но не доказана документацией набора.",
                "Первичная публикация и опубликованные KM/Гринвуд именно для этого набора полностью не сверены.",
                "Пакетная лицензия не объявляется отдельным разрешением правообладателя первичных данных.",
            ],
        }
        (destination / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(destination)
        raise
    return observations


def main(argv: list[str] | None = None) -> int:
    """Подготовить один из двух наборов из сохранённого CSV без скачивания."""
    parser = argparse.ArgumentParser(description="Подготовка реальных данных: 0 — событие, 1 — цензурирование.")
    parser.add_argument("dataset", choices=tuple(SPECS), help="Выбранный набор.")
    parser.add_argument("source", type=Path, help="Локальный исходный CSV из Rdatasets.")
    parser.add_argument("output_dir", type=Path, help="Новый каталог набора; существующий не перезаписывается.")
    args = parser.parse_args(argv)
    try:
        path = prepare_dataset(args.dataset, args.source, args.output_dir)
    except (ValueError, OSError) as error:
        print(f"Ошибка подготовки данных: {error}", file=sys.stderr)
        return 2
    print(f"Подготовлены реальные данные: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
