# GATES — лист В6-H22R3 (LightGBM h22: третий набор гипотез, дивидендный сигнал и календарь событий на дату цели), analitik, 04.12.2026

Все команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Файл записан до первого счёта (13:20 по `date`), все EVIDENCE были `pending`; заполнены выводом прогона 04.12.2026 13:37 (по `date`). Формулировки гейтов и EXPECT не менялись.

## G1 — не меньше четырёх карточек `H22-16…` со всеми полями
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r3/diag/check_r3.py cards`
EXPECT: `cards: OK, карточек K, полей не хватает 0`, K ≥ 4
EVIDENCE: `cards: OK, карточек 6, полей не хватает 0`, rc 0. Первый прогон (13:36) дал отказ: у H22-21 раздел «Число обучений» короче порога; карточка исправлена, прогон повторён.

## G2 — диагностика воспроизводится одной командой, только строки t⁺ ≤ 31.12.2021 (иначе отказ)
CHECK: `python3 -W ignore docs/plany/lgbm/gipotezy_h22_r3/diag/diag_r3.py --check`
EXPECT: последняя строка `check: OK`; в выводе `max t⁺` не позже 2021-12-31
EVIDENCE: `строк dev 21097, max t⁺ 2021-12-30, max дата панели 2021-12-30, max дата гэпа 2021-12-20; входов 44; строк гипотез 158` … `check: OK`, rc 0. Неизвестный аргумент (`--help`) — отказ без записи, rc 2.

## G3 — новых чисел full нет; файлы full / fwd / OTL и запрещённые каталоги не читались
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r3/diag/check_r3.py nofull`
EXPECT: `nofull: OK`
EVIDENCE: `nofull: OK`, rc 0

## G4 — у каждого ожидания карточки — число диагностики (ссылка на существующую таблицу `diag/E*.csv`) или слова «оценка без расчёта»
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r3/diag/check_r3.py expect`
EXPECT: `expect: OK, карточек K, без основания 0`
EVIDENCE: `expect: OK, карточек 6, без основания 0`, rc 0

## G5 — у каждого ряда событий записаны источник и PIT-статус (дата известности: есть / нет / правило)
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r3/diag/check_r3.py pit`
EXPECT: `pit: OK, рядов событий N, без источника 0, без PIT-статуса 0`, N ≥ 6
EVIDENCE: `pit: OK, рядов событий 20, без источника 0, без PIT-статуса 0`, rc 0

## G6 — базы диагностики равны принятым рядам, а слой K1 над F3 воспроизводит известный ответ
CHECK: `python3 -W ignore docs/plany/lgbm/gipotezy_h22_r3/diag/diag_r3.py --check`
EXPECT: строка `М17 dev F3 0.526468, S4 0.492489, ENS 0.434459; K1 над F3 0.50347` (известный ответ — `docs/otchety/gl3v/T4/K1/K1_DEV.md`, разд. 4: LGBM h22 0,52647 → 0,50347; допуск 5e-6)
EVIDENCE: `М17 dev F3 0.526468, S4 0.492489, ENS 0.434459; K1 над F3 0.50347`, rc 0

## G7 — PORYADOK.md называет первые три гипотезы и число обучений
CHECK: `python3 docs/plany/lgbm/gipotezy_h22_r3/diag/check_r3.py order`
EXPECT: `order: OK, первых три: …, обучений названо`
EVIDENCE: `order: OK, первых три: H22-16, H22-18, H22-17; обучений названо у 6 карточек из 6`, rc 0

## G8 — файлы листа только в своём каталоге, не закоммичены и не добавлены в индекс
CHECK: `git status --short | grep -v '^??' | grep gipotezy_h22_r3 | wc -l`
EXPECT: `0`
EVIDENCE: `0`; `git status --short | grep gipotezy_h22_r3` → `?? docs/plany/lgbm/gipotezy_h22_r3/`

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
