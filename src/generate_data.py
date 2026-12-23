"""Воспроизводимые модельные испытания с независимым правым цензурированием."""

import argparse
from dataclasses import dataclass
import json
from numbers import Integral, Real
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .data import SurvivalData


@dataclass(frozen=True)
class ModelSample:
    """Модельные наблюдения и скрытые времена для проверки механизма генерации."""

    data: SurvivalData
    failure_times: NDArray[np.float64]
    censoring_times: NDArray[np.float64]
    seed: int
    failure_scale: float
    censoring_scale: float

    def metadata(self) -> dict:
        """Записать параметры, механизм наблюдения и фактическую долю цензурирования."""
        return {
            "kind": "Модельные данные, не реальные испытания",
            "seed": self.seed,
            "n": self.data.n,
            "generator": "numpy.random.Generator(PCG64)",
            "numpy_version": np.__version__,
            "failure_distribution": "exponential",
            "failure_scale": self.failure_scale,
            "censoring_distribution": "exponential",
            "censoring_scale": self.censoring_scale,
            "independent_censoring": True,
            "observation_rule": "time=min(T,C); censored=0 при T<=C, иначе 1",
            "time_unit": "условные единицы",
            "censoring_fraction": float(np.mean(self.data.censor_flags)),
        }


def simulate_sample(
    n: int = 50, seed: int = 42, failure_scale: float = 10.0, censoring_scale: float = 14.0
) -> ModelSample:
    """Сгенерировать независимые экспоненциальные T и C, наблюдать min(T,C).

    scale — среднее время соответствующего распределения. Статус отказа 0
    устанавливается при T<=C. Seed и алгоритм PCG64 фиксируются явно.
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n <= 0:
        raise ValueError("Размер модельной выборки должен быть положительным целым числом.")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Seed должен быть неотрицательным целым числом.")
    for scale in (failure_scale, censoring_scale):
        if isinstance(scale, bool) or not isinstance(scale, Real) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Масштабы модельных распределений должны быть конечными положительными числами.")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    failure_times = rng.exponential(float(failure_scale), size=int(n))
    censoring_times = rng.exponential(float(censoring_scale), size=int(n))
    observed_times = np.minimum(failure_times, censoring_times)
    censor_flags = (failure_times > censoring_times).astype(np.int64)
    data = SurvivalData(observed_times, censor_flags)
    failure_times.setflags(write=False)
    censoring_times.setflags(write=False)
    return ModelSample(data, failure_times, censoring_times, int(seed), float(failure_scale), float(censoring_scale))


def save_sample(sample: ModelSample, directory: str | Path) -> Path:
    """Сохранить модельный CSV, скрытые времена и JSON в новом каталоге."""
    target = Path(directory).resolve()
    target.mkdir(parents=True, exist_ok=False)
    try:
        pd.DataFrame({"time": sample.data.times, "censored": sample.data.censor_flags}).to_csv(
            target / "observations.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame({
            "T": sample.failure_times,
            "C": sample.censoring_times,
            "time": np.minimum(sample.failure_times, sample.censoring_times),
            "censored": (sample.failure_times > sample.censoring_times).astype(np.int64),
        }).to_csv(target / "latent.csv", index=False, encoding="utf-8-sig")
        (target / "metadata.json").write_text(
            json.dumps(sample.metadata(), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(target)
        raise
    return target / "observations.csv"


def main(argv: list[str] | None = None) -> int:
    """Создать демонстрационный модельный набор без перезаписи существующих данных."""
    parser = argparse.ArgumentParser(description="Модельные данные: независимые T и C, наблюдения min(T,C).", add_help=False)
    parser.add_argument("-h", "--help", action="help", help="Показать справку и завершить работу.")
    parser.add_argument("--n", type=int, default=50, help="Размер выборки (50).")
    parser.add_argument("--seed", type=int, default=42, help="Seed генератора (42).")
    parser.add_argument("--failure-scale", type=float, default=10.0, help="Среднее время отказа (10).")
    parser.add_argument("--censoring-scale", type=float, default=14.0, help="Среднее время цензурирования (14).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Новый каталог набора, по умолчанию data/model_seed<seed>.")
    args = parser.parse_args(argv)
    try:
        sample = simulate_sample(args.n, args.seed, args.failure_scale, args.censoring_scale)
        directory = args.output_dir if args.output_dir is not None else Path("data") / f"model_seed{args.seed}"
        path = save_sample(sample, directory)
    except FileExistsError:
        print("Ошибка: каталог модельных данных уже существует; выберите новый --output-dir.", file=sys.stderr)
        return 2
    except (ValueError, OSError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    print(f"Модельные данные сохранены: {path}")
    print(f"n={sample.data.n}; seed={sample.seed}; доля цензурирования={sample.metadata()['censoring_fraction']:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
