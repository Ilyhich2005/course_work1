# Общий сценарий сравнения: реализация и проверка

Дата: 2026-11-16. Реализован `src/comparison.py`; исходные оцениватели и прежний CLI не менялись. Это программное объединение уже проверенных методов, не новая математическая оценка и не полная литературная готовность курсовой.

## Постановка и API

Источники/соглашения прочитаны перед реализацией: актуальное начало TASKS.md, `../notes/comparison_methods.md` §2/§7, `../development_plan.md`, `../../SOURCES.md`. Формулы не изменялись и новых неподтверждённых номеров/страниц не добавлено.

- `compare_csv(path, *, edges, time_unit, title, grid_note, rtol, max_iter) -> ComparisonResult`: четыре готовых оценивателя на одних исходных парах, явная сетка и общий горизонт max(time). Параметры Weibull передаются его модулю; статус неуспеха не прерывает KM/NA/LT.
- `ComparisonResult.to_frame()`: таблица в нуле и на правых границах LT. Для KM/NA используется searchsorted(side='right'), то есть учёт всех событий <=t. Нет интерполяции LT.
- `comparison_figure(result)`: точные post-ступени KM/NA, LT только маркерами, Weibull как модельная кривая из 501 точки только внутри наблюдаемого горизонта. Цензурирования показаны на KM. Без ДИ.
- `save_comparison`: новые отдельные каталоги out/figures, без перезаписи и вложенных путей; откат новых каталогов при ошибке записи. Возвращает 7 путей: 4 CSV, JSON, TXT, PNG.
- Отдельный CLI `python -m src.comparison`, обязательны новое имя запуска и выбор `--edges ...` либо `--intervals J`. Старый `src.main` и его выходные форматы не расширялись.

Сводка сохраняет исходный SHA-256, точные edges, единицы/горизонт, число событий/потерь, параметры/диагностику Weibull, происхождение методов, ограничения, версии и хеши шести Python-модулей. Источник проверяется на изменение во время чтения. Сходимость/совпадение не объявляются проверкой распределения или независимости цензурирования.

При недоступном Weibull его столбец остаётся пустым со статусом каждой строки, в JSON параметры null и причина, кривая не рисуется. Причина также указана в TXT и примечании PNG. Численные неудачи не заменяются параметрами по умолчанию.

## Автоматические проверки

`tests/test_comparison.py`: **33 новые проверки**, включая параметризацию.

- Ручные значения KM=3/5 и LT=5/9 при t=3; NA по независимым дробям, нулевая начальная точка.
- Совпавшие события/потери на узле, отсутствие события на другом узле и точные исходные пары всех методов.
- Без событий, отсутствие конечного ММП и численная неудача Weibull: остальные оценки доступны, статус/пропуски сохраняются в CSV/JSON, ложной кривой нет.
- Топология графика: post-ступени в точных временах, LT без линии, все x в [0,tau], отсутствие полос ДИ, единицы.
- Реальные наборы отдельно, сетки 5/10: общий горизонт, число объектов, значения NA>=KM; это структурный тест, не опубликованный эталон этих данных.
- Метаданные/SHA-256, строгий JSON, кодировка CSV и PNG, все семь файлов.
- Конфликт любого каталога до записи, откат при имитации ошибки PNG, невалидные имена и вложенные каталоги.
- Невалидные сетки/подписи; настоящий subprocess `python -m` с равномерной сеткой, запрет перезаписи, CLI с явными edges и ошибочные параметры.

Фактические команды:

```text
.venv/bin/python -m pytest tests/test_comparison.py -q
33 passed in 40.92s

.venv/bin/python -m pytest -q
403 passed in 120.56s (0:02:00)

.venv/bin/python -m pip check
No broken requirements found.
```

LSP новых Python-файлов чистый; hover подтвердил `compare_csv(...) -> ComparisonResult`. Это ответ LSP, не только tree-sitter. Конфигурация и зависимости не менялись. Предыдущие 370 тестов относятся к этапу Weibull; отдельно перед этим сравнением baseline повторно не запускался, итоговая полная регрессия включает все прежние тесты.

## Выполненные запуски

```bash
.venv/bin/python -m src.comparison data/manual.csv --edges 0 3 5 --run-name comparison-first-manual
.venv/bin/python -m src.comparison data/real/genfan/observations.csv --intervals 5 --time-unit часы --title 'Сравнение оценок: genfan' --run-name comparison-first-genfan-5
.venv/bin/python -m src.comparison data/real/genfan/observations.csv --intervals 10 --time-unit часы --title 'Сравнение оценок: genfan' --run-name comparison-first-genfan-10
.venv/bin/python -m src.comparison data/real/tongue_diploid/observations.csv --intervals 5 --time-unit недели --title 'Сравнение оценок: tongue_diploid' --run-name comparison-first-tongue_diploid-5
.venv/bin/python -m src.comparison data/real/tongue_diploid/observations.csv --intervals 10 --time-unit недели --title 'Сравнение оценок: tongue_diploid' --run-name comparison-first-tongue_diploid-10
```

Все пять команд завершились успешно, создали новые каталоги `out/<run-name>/` и `figures/<run-name>/`. Старые результаты не удалялись и не перезаписывались. Прежний полный CLI-анализ не запускался заново. Визуально просмотрены PNG genfan-5 и tongue_diploid-10: подписи/легенда читаются, LT только узлами, никаких полос ДИ или продолжений кривых за горизонт. Другие PNG проверены как созданные файлы, не заявляется их отдельная визуальная проверка.

Числа, интерпретация и команды повторов — `../comparison_walkthrough.md`. Хеши входов и исходников всех пяти сохранённых запусков дополнительно подтверждены командой. Опубликованные числовые эталоны genfan/tongue не найдены этим этапом. Чувствительность LT к 5/10 интервалам не является оценкой ошибки или основанием выбрать победителя.

Для пересчёта сводной таблицы без записи поверх результатов:

```python
import json
from pathlib import Path
import pandas as pd
from src.comparison import compare_csv

for summary_path in Path('out').glob('comparison-first-*/summary.json'):
    saved = json.loads(summary_path.read_text(encoding='utf-8'))
    result = compare_csv(saved['input_file'], edges=saved['edges'],
                         time_unit=saved['time_unit'], title=saved['title'],
                         grid_note=saved['grid_note'],
                         rtol=saved['weibull']['rtol'], max_iter=saved['weibull']['max_iter'])
    assert result.source_sha256 == saved['input_sha256']
    pd.testing.assert_frame_equal(result.to_frame(),
        pd.read_csv(summary_path.parent / 'comparison.csv'),
        check_dtype=False, rtol=1e-12, atol=1e-14)
```

Приведённый пересчёт дополнительно выполнен: все пять таблиц совпали с rtol=1e-12/atol=1e-14, входные хеши подтверждены. Старые файлы не изменялись.

## Границы готовности

Программное объединение завершено. Литературная проверка LT, окончательные предметные сетки, современные ДИ и терминальная дисперсия KM, t-порог/df и роль МНК остаются открытыми. Сравнительный график не закрывает эти вопросы.

Далее приоритет — связный текст и литературная сверка: закончить объяснение KM/Гринвуда, использовать готовые расчёты в практической части, затем собрать новый материал к консультации. Новый HTML/PDF, основной отчёт и перенос на ноутбук этим этапом не выполнялись.
