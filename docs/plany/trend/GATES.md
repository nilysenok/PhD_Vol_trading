# GATES — трендовые S3/S4, этап 1 (Т-001)

Каталог команд: корень копии `PhD_Vol_trading_gl3v_trend`. EVIDENCE — перезапуск дирижёра 04.12.2026 (время по `date`).

G1 (Л1). Инвентарь: код S3/S4, сетки A и B/C/D, выбранные параметры по годам, файлы прогнозов, горизонт и версия модели для B, C, D.
CHECK: `python3 scripts/trend/inventar_check.py`
EXPECT: `OK` — каждый путь и sha из `docs/plany/trend/INVENTAR.md` существует и совпадает; rc 0
EVIDENCE: 14:44 — `OK`. Оговорка: сверка с таблицами 2.14, 2.15, 2.18–2.25 не сделана — текста диссертации с этими номерами в копиях нет (вопрос владельцу); сетки сверены с `FINAL_GRIDS.txt` и кодом.

G2 (Л2). Метрики подхода A из сохранённых позиций: таблица «показатель, напечатано, воспроизведено, расхождение, причина» для S3 и S4; определение каждого показателя названо.
CHECK: `python3 scripts/trend/metriki.py --check`
EXPECT: `OK`, таблица `docs/plany/trend/METRIKI.md` равна пересборке; rc 0
EVIDENCE: 14:44 — `OK`

G3 (Л2). То же для B, C, D (Шарп) и корреляции S3–S4.
CHECK: `python3 scripts/trend/metriki.py --check`
EXPECT: как G2
EVIDENCE: 14:44 — `OK`

G4 (Л3). Перезапуск кода из сырых данных: позиции A для S3, S4 сверены с сохранёнными; расхождение — по бумагам и годам с причиной.
CHECK: `python3 scripts/trend/perezapusk.py --check`
EXPECT: `OK`, сводка расхождений равна `docs/plany/trend/PEREZAPUSK.md`; rc 0
EVIDENCE: 14:44 — `OK` (A: доля равных 1,0, max |Δ| = 0)

G5 (Л3). То же для B, C, D на исходных прогнозах диссертации.
CHECK: `python3 scripts/trend/perezapusk.py --check`
EXPECT: как G4
EVIDENCE: 14:44 — `OK` (B, D: 1,0; C: 1,0 на общих строках, 5 блоков отсутствуют в сохранённом)

G6 (Л6). Одна команда пересчёта B, C, D: вход — файл прогнозов; на исходных прогнозах даёт результат G5 побитно.
CHECK: `python3 scripts/trend/pereschet.py --prognozy moex_volatility/results/final/strategies/data/vpred_aligned.parquet --check`
EXPECT: `OK`; rc 0
EVIDENCE: 13:56–14:18 — `{'only_a': 0, 'only_b': 0, 'dpos': 0, 'dret': 0, 'n': 147840}`, `OK`. Повтор после Л7б — см. журнал.

G7 (Л6). Тесты пересчёта с мутациями.
CHECK: `python3 -m pytest tests/test_trend_*.py -q`
EXPECT: все пройдены, rc 0
EVIDENCE: 14:44 — `112 passed, 1 skipped in 70.79s` (пропущен полный прогон под `TREND_SLOW=1` — это G6)

G8 (Л5). Разбор эффекта C и D: какие сделки и в какие периоды отсекаются, по годам и бумагам.
CHECK: `python3 scripts/trend/effekt_cd.py --check`
EXPECT: `OK`, таблицы `docs/plany/trend/EFFEKT_CD.md` равны пересборке; rc 0
EVIDENCE: 14:44 — `OK`

G9. Данные с 02.03.2026 не читались ни одним скриптом `scripts/trend/`.
CHECK: `python3 -m pytest tests/test_trend_granica.py -q`
EXPECT: пройден, rc 0
EVIDENCE: 14:44 — в составе 112 passed. Фактически в данных диссертации строк после 03.02.2026 нет.

G10 (П). Независимая проверка каждого результата Л1–Л7.
CHECK: ручной — вердикты в `docs/plany/trend/VERIFY_*.md`
EXPECT: по каждому листу «воспроизведено» либо перечень замечаний, закрытых автором
EVIDENCE: `VERIFY_P1.md` (Л1–Л3), `VERIFY_P2.md` (Л4–Л6), `VERIFY_P3.md` (Л7б) — воспроизведено; замечания закрыты Л7а, Л7б, Л7в; незакрытое названо в отчёте («требует решения»).

G11 (Л4). Цепочка «позиции → напечатанный Шарп» формулой `stage5c`.
CHECK: `python3 scripts/trend/sharpe_pech.py --check`
EXPECT: `OK`; rc 0
EVIDENCE: 14:44 — `OK` (8 ячеек, расхождение с напечатанным +0,001…+0,014; исходный ряд ставки отсутствует)
