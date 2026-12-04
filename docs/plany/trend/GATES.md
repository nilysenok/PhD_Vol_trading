# GATES — трендовые S3/S4, этап 1 (Т-001)

Каталог команд: корень копии `PhD_Vol_trading_gl3v_trend`.

G1 (Л1). Инвентарь: код S3/S4, сетки A и B/C/D против табл. 2.14, 2.15, 2.18–2.25, выбранные параметры по годам, файлы прогнозов, горизонт и версия модели для B, C, D.
CHECK: `python3 scripts/trend/inventar_check.py`
EXPECT: `OK` — каждый путь и sha из `docs/plany/trend/INVENTAR.md` существует и совпадает; rc 0
EVIDENCE: pending

G2 (Л2). Метрики подхода A из сохранённых позиций: таблица «показатель, напечатано, воспроизведено, расхождение, причина» для S3 и S4; определение каждого показателя названо.
CHECK: `python3 scripts/trend/metriki.py --check`
EXPECT: `OK`, таблица `docs/plany/trend/METRIKI.md` равна пересборке; rc 0
EVIDENCE: pending

G3 (Л2). То же для B, C, D (Шарп) и корреляции S3–S4.
CHECK: `python3 scripts/trend/metriki.py --check`
EXPECT: как G2
EVIDENCE: pending

G4 (Л3). Перезапуск кода из сырых данных: позиции A для S3, S4 (дневной ТФ, 2022 — 27.02.2026) сверены с сохранёнными; расхождение — по бумагам и годам с причиной.
CHECK: `python3 scripts/trend/perezapusk.py --check`
EXPECT: `OK`, сводка расхождений равна `docs/plany/trend/PEREZAPUSK.md`; rc 0
EVIDENCE: pending

G5 (Л3). То же для B, C, D на исходных прогнозах диссертации.
CHECK: `python3 scripts/trend/perezapusk.py --check`
EXPECT: как G4
EVIDENCE: pending

G6 (Л4). Одна команда пересчёта B, C, D: вход — файл прогнозов; на исходных прогнозах даёт результат G5 побитно.
CHECK: `python3 scripts/trend/pereschet.py --prognozy <исходный файл> --check`
EXPECT: `OK`; rc 0
EVIDENCE: pending

G7 (Л4). Тесты пересчёта с мутациями (сдвиг прогноза +1 день; данные после 27.02.2026; параметры стратегии изменены).
CHECK: `python3 -m pytest tests/test_trend_*.py -q`
EXPECT: все пройдены, rc 0
EVIDENCE: pending

G8 (Л4). Разбор эффекта C и D: какие сделки и в какие периоды отсекаются, по годам и бумагам.
CHECK: `python3 scripts/trend/effekt_cd.py --check`
EXPECT: `OK`, таблицы `docs/plany/trend/EFFEKT_CD.md` равны пересборке; rc 0
EVIDENCE: pending

G9. Данные с 02.03.2026 не читались ни одним скриптом `scripts/trend/`.
CHECK: `python3 -m pytest tests/test_trend_granica.py -q`
EXPECT: пройден, rc 0
EVIDENCE: pending

G10 (П). Независимая проверка каждого результата Л1–Л4.
CHECK: ручной — вердикты в `docs/plany/trend/VERIFY_*.md` (проверку нельзя выразить одной командой: чтение отчётов проверяющих)
EXPECT: по каждому листу «воспроизведено» либо перечень замечаний, закрытых автором
EVIDENCE: pending
