"""Сквозная проверка запуска полного анализа через python -m src.main."""

import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_cli_module_and_no_overwrite(tmp_path):
    """Пользовательская команда создаёт результаты, повтор не перезаписывает их."""
    command = [
        sys.executable, "-m", "src.main", "data/manual.csv",
        "--method", "loglog", "--confidence-level", "0.9", "--tau", "4.5",
        "--run-name", "cli", "--output-dir", str(tmp_path / "out"),
        "--figures-dir", str(tmp_path / "figures"), "--time-unit", "часы",
    ]
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    process = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, encoding="utf-8", timeout=60)
    assert process.returncode == 0, process.stderr
    assert "Медиана: 4" in process.stdout
    assert "Результаты сохранены" in process.stdout
    assert "loglog" in process.stdout
    assert "Пошаговый расчёт:" in process.stdout
    assert "Движение множества риска:" in process.stdout
    assert (tmp_path / "out" / "cli" / "calculation.csv").is_file()
    assert (tmp_path / "out" / "cli" / "observations.csv").is_file()
    summary_path = tmp_path / "out" / "cli" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["confidence_level"] == 0.9
    assert summary["time_unit"] == "часы"
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    repeated = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, encoding="utf-8", timeout=60)
    assert repeated.returncode == 2
    assert "уже существует" in repeated.stderr
    assert "Traceback" not in repeated.stderr
    after = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert before == after
