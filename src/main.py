"""Полный запуск: python -m src.main CSV [параметры]."""

import argparse
from pathlib import Path
import sys

from .analysis import analyze_csv, default_run_name, save_analysis


def build_parser() -> argparse.ArgumentParser:
    """Описать входной файл, метод, уровень доверия, горизонт и пути результатов."""
    parser = argparse.ArgumentParser(
        description="Каплан–Мейер: CSV → таблица, сводка и PNG. 0 — отказ, 1 — цензурирование.",
        epilog="Существующие результаты не перезаписываются: для повтора выберите другое --run-name.",
        add_help=False,
    )
    parser.add_argument("-h", "--help", action="help", help="Показать справку и завершить работу.")
    parser.add_argument("input_csv", type=Path, help="CSV в UTF-8 со столбцами time,censored.")
    parser.add_argument("--confidence-level", type=float, default=0.95, help="Доверительная вероятность (по умолчанию 0.95).")
    parser.add_argument("--method", default="auto", help="Метод: auto, student, normal, loglog (по умолчанию auto).")
    parser.add_argument("--tau", type=float, default=None, help="Горизонт RMST, по умолчанию конец наблюдения.")
    parser.add_argument("--time-unit", default="условные единицы", help="Единицы времени в сводке и на графике.")
    parser.add_argument("--title", default="Оценка Каплана–Мейера", help="Заголовок графика и сводки.")
    parser.add_argument("--run-name", default=None, help="Уникальное имя запуска, по умолчанию имя CSV без расширения.")
    parser.add_argument("--output-dir", type=Path, default=Path("out"), help="Каталог таблиц и сводок (по умолчанию out).")
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"), help="Каталог графиков (по умолчанию figures).")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Прочитать параметры, провести анализ и вывести сводку с путями файлов."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = analyze_csv(
            args.input_csv, confidence_level=args.confidence_level, method=args.method,
            tau=args.tau, time_unit=args.time_unit, title=args.title,
        )
        run_name = args.run_name if args.run_name is not None else default_run_name(args.input_csv)
        paths = save_analysis(result, run_name, args.output_dir, args.figures_dir)
    except (ValueError, OSError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    print(result.summary_text(), end="")
    print("Результаты сохранены:")
    print(f"Таблица CSV: {paths['table']}")
    print(f"Пошаговый расчёт: {paths['calculation']}")
    print(f"Движение множества риска: {paths['observations']}")
    print(f"Сводка JSON: {paths['summary_json']}")
    print(f"Сводка TXT: {paths['summary_text']}")
    print(f"График PNG: {paths['figure']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
