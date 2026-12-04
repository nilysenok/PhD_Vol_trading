# GATES — лист В9-H22R4 (LightGBM h22: четвёртый набор гипотез над ENS, только dev), analitik, 04.12.2026

Все команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Файл записан до первого счёта (22:03 по `date`), все EVIDENCE были `pending`; заполнены выводом прогона 04.12.2026 22:22 (по `date`). Формулировки гейтов и EXPECT не менялись.

## G0 — база воспроизведена: ENS своей диагностикой равен 0,434459 (первая строка вывода)
CHECK: `python3 -W ignore docs/plany/lgbm/gipotezy_h22_r4/diag/diag_r4.py --check | head -1`
EXPECT: `ENS М17 dev: файл 0.434459, пересчёт 0.434459, max |Δ ln F| ≤ 1e-12`
EVIDENCE: `ENS М17 dev: файл 0.434459, пересчёт 0.434459, max |Δ ln F| ≤ 1e-12` (max |Δ ln F| = 0,0 по `diag/Q0_meta.csv`); код возврата диагностики 0

## G1 — не меньше пяти карточек `H22-22…` со всеми полями
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r4/diag/check_r4.py cards`
EXPECT: `cards: OK, карточек K, полей не хватает 0`, K ≥ 5
EVIDENCE: `cards: OK, карточек 7, полей не хватает 0`, rc 0. Первый прогон (22:21) — отказ: у H22-26 и H22-28 раздел «Число обучений» короче порога; карточки дополнены, прогон повторён.

## G2 — диагностика одной командой, только t⁺ ≤ 31.12.2021 (иначе отказ)
CHECK: `python3 -W ignore docs/plany/lgbm/gipotezy_h22_r4/diag/diag_r4.py --check`
EXPECT: последняя строка `check: OK`; в выводе `max t⁺` не позже 2021-12-31; строк гипотез N > 0
EVIDENCE: `строк dev 21097, max t⁺ 2021-12-30, дата прогноза по 2021-11-30; входов 125; строк гипотез 81` … `check: OK`, rc 0. Неизвестный аргумент (`--help`) — отказ без записи, rc 2; путь с full или каталогом итогов — отказ `r4_lib.guard_path` (проверено вызовом).

## G3 — чисел full нет; файлы full / fwd / OTL и запрещённые каталоги не читались
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r4/diag/check_r4.py nofull`
EXPECT: `nofull: OK`
EVIDENCE: `nofull: OK`, rc 0

## G4 — ожидание каждой карточки — число диагностики (ссылка на существующую таблицу `diag/Q*.csv`) или слова «оценка без расчёта»
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r4/diag/check_r4.py expect`
EXPECT: `expect: OK, карточек K, без основания 0`
EVIDENCE: `expect: OK, карточек 7, без основания 0`, rc 0

## G5 — PORYADOK.md называет первые три гипотезы и число обучений
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r4/diag/check_r4.py order`
EXPECT: `order: OK, первых три: …, обучений названо`
EVIDENCE: `order: OK, первых три: H22-23, H22-24, H22-25; обучений названо у 7 карточек из 7`, rc 0

## G6 — список вариантов записан до счёта; число строк таблиц равно числу, названному в отчёте
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r4/diag/check_r4.py rows`
EXPECT: `rows: OK, строк гипотез N (Q-таблицы), в отчёте N`
EVIDENCE: `rows: OK, строк гипотез 81 (Q-таблицы), в Q0_meta 81, в отчёте 81`, rc 0. Список вариантов — `diag/PLAN_R4.md` (записан 22:05, до первого прогона 22:06); 5 строк добавлены после просмотра и помечены.

## G7 — файлы листа только в своём каталоге, не в индексе
CHECK: `git status --short | grep -v '^??' | grep gipotezy_h22_r4 | wc -l`
EXPECT: `0`
EVIDENCE: `0`; `git status --short | grep gipotezy_h22_r4` → `?? docs/plany/lgbm/gipotezy_h22_r4/`

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
