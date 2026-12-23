"""Проверка пользовательской команды демонстрации ядра."""

import os
from pathlib import Path
import subprocess
import sys


def test_demo_module():
    """Запустить демонстрацию как модуль и проверить вывод ручного расчёта."""
    process = subprocess.run(
        [sys.executable, "-m", "src.demo"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=30,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    assert "Метод ДИ: student" in process.stdout
    assert "n=5" in process.stdout
    assert "df=4" in process.stdout
    assert "Медиана: 4" in process.stdout
    assert "RMST(tau=5): 3.3" in process.stdout
    assert "S=0: интервал недоступен" in process.stdout
