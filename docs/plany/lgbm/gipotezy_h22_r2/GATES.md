# GATES — лист В4-H22R2 (LightGBM h22: второй набор гипотез), analitik, 04.12.2026

Все команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Файл записан до работы, все EVIDENCE были `pending`; заполнены выводом прогона 04.12.2026 12:26 (по `date`). Формулировки гейтов и EXPECT не менялись.

## G1 — не меньше шести карточек `H22-8…` со всеми полями
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r2/diag/check_r2.py cards`
EXPECT: `cards: OK, карточек K, полей не хватает 0`, K ≥ 6
EVIDENCE: `cards: OK, карточек 8, полей не хватает 0`, rc 0

## G2 — диагностика воспроизводится одной командой, только строки t⁺ ≤ 31.12.2021 (иначе отказ)
CHECK: `python3 -W ignore docs/plany/lgbm/gipotezy_h22_r2/diag/diag_r2.py --check`
EXPECT: последняя строка `check: OK`; в выводе `max t⁺` не позже 2021-12-31
EVIDENCE: `строк dev 21097, max t⁺ 2021-12-30, max дата панели 2021-12-30; входов 63; строк гипотез 187` … `check: OK`, rc 0. Неизвестный аргумент (`--help`) — отказ без записи, rc 2.

## G3 — новых чисел full нет; файлы full / fwd / OTL не читались
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r2/diag/check_r2.py nofull`
EXPECT: `nofull: OK`
EVIDENCE: `nofull: OK`, rc 0. Оговорка: список скриптов в проверке не включает добавленный позже `diag/r2_s4.py`; он проверен отдельно: `grep -c "parquet\|full\|fwd\|OTL" diag/r2_s4.py` → `0` (файлов сам не читает).

## G4 — PORYADOK.md называет первые три гипотезы и число обучений
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r2/diag/check_r2.py order`
EXPECT: `order: OK, первых три: …, обучений названо`
EVIDENCE: `order: OK, первых три: H22-10, H22-11, H22-12; обучений названо у 8 карточек из 8`, rc 0

## G5 — у каждого ожидания карточки — число диагностики (ссылка на таблицу `diag/R*.csv`) или слова «оценка без расчёта»
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r2/diag/check_r2.py expect`
EXPECT: `expect: OK, карточек K, без основания 0`
EVIDENCE: `expect: OK, карточек 8, без основания 0`, rc 0

## G6 — база диагностики равна принятому ряду: М17 dev ряда «срез → пол» 0,500606, F3 0,526468
CHECK: `python3 -W ignore docs/plany/lgbm/gipotezy_h22_r2/diag/diag_r2.py --check`
EXPECT: строка `М17 dev F3 0.526468, S3 0.500606`
EVIDENCE: `М17 dev F3 0.526468, S3 0.500606`, rc 0

## G7 — файлы листа только в своём каталоге, не закоммичены и не добавлены в индекс
CHECK: `git status --short | grep -v '^??' | grep gipotezy_h22_r2 | wc -l`
EXPECT: `0` (в индексе моих файлов нет; каталог виден как неотслеживаемый)
EVIDENCE: `0`; `git status --short | grep gipotezy_h22_r2` → `?? docs/plany/lgbm/gipotezy_h22_r2/`

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
