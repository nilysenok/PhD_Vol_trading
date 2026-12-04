# GATES — В6-H22G, кандидаты H22-11.ENS и H22-10.S4 (одним кодом), kodir, 04.12.2026

Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `P=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. `--gate` на реальных данных не запускается.

## G1 — `--dev-equal` для H22-11.ENS: max |Δ ln F| = 0, отметка записана
CHECK: `python3 -m models_v2.gl3v.lgbm_h22g --cand H22-11.ENS --dev-equal --data-root $P`
EXPECT: rc 0; «max |Δ ln F| = 0.0, побитно: да» по 21097 строкам к `h22c/MON_ALL.h22.dev.parquet`; М17 dev 0,434459; файл-отметка с sha кода
EVIDENCE: rc 0; «H22-11.ENS ENS: строк 21097, max |Δ ln F| = 0.0, побитно: да»; «М17 dev 0.434459 (отчёт H22C 0.434459); sha кода be6bee8d…4ea9»; отметка `data/regen/gl3v_lgbm/h22g/DEV_EQUAL_OK.H22-11.ENS.json` (прогон 04.12 13:26)

## G2 — `--dev-equal` для H22-10.S4
CHECK: `python3 -m models_v2.gl3v.lgbm_h22g --cand H22-10.S4 --dev-equal --data-root $P`
EXPECT: rc 0; max |Δ ln F| = 0.0 для S3 (к h22a), CAP, S4 (к h22c); М17 dev 0,492489; отметка
EVIDENCE: rc 0; S3, CAP, S4 — по 21097 строк, max |Δ ln F| = 0.0, побитно: да; «М17 dev 0.492489 (отчёт H22C 0.492489)»; отметка `DEV_EQUAL_OK.H22-10.S4.json`

## G3 — тесты зелёные, мутанты пойманы
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_h22g_cal.py tests/test_gl3v_lgbm_h22g_dev.py tests/test_gl3v_lgbm_h22g_gate.py -q -s | grep -E "MUTANT-CAUGHT|passed|failed"`
EXPECT: все passed; строки MUTANT-CAUGHT (замок после чтения, чтение без фильтра, параметр слоя видит будущее, якорь d+1, режим дня d+1, «<» вместо «≤», sha MON не проверяется, sha замыкания)
EVIDENCE: «66 passed, 2 skipped in 206.90s» (2 skipped — тесты sha MON для S4, S4 MON не читает); MUTANT-CAUGHT: future_pairs ×2, anchor_plus1 ×2, regime_next_day ×2, замок после чтения ×2, чтение без фильтра ×2, «<» вместо «≤» ×2, sha MON не проверяется, sha замыкания

## G4 — `--gate` без строки в VOROTA.csv: отказ до чтения, ни замка, ни ряда, ни результата (оба кандидата)
CHECK: `python3 -m models_v2.gl3v.lgbm_h22g --cand H22-11.ENS --gate --data-root $P; echo rc=$?` (и для H22-10.S4); `ls data/regen/gl3v_lgbm/h22g docs/plany/lgbm/vorota/H22-11.ENS`
EXPECT: «отказ --gate (данные не читались, ничего не записано)», rc 3; нет замка, ряда, VOROTA_REZULTAT
EVIDENCE: оба: «отказ --gate (данные не читались, ничего не записано): - нет строки <K> в VOROTA.csv», rc=3; в `h22g/` только две отметки DEV_EQUAL_OK; в `vorota/H22-11.ENS` — DOPOLNENIE.md, GATES.md. Отказы на тестах: 8 причин × 2 кандидата (`test_gate_refusals_before_any_read`)

## G5 — sha замыкания кода: `--sha` стабилен
CHECK: `python3 -m models_v2.gl3v.lgbm_h22g --sha` (дважды)
EXPECT: одинаковые 64 hex; равен sha в отметках dev-equal
EVIDENCE: `be6bee8d75248d56924c5dca3fdf13bddbd3cbe8b95eeae66f24811adfec4ea9` дважды; в обеих отметках то же

## G6 — ряд MON full: версия, зёрна, шаги, sha
CHECK: РУЧНОЙ (метаданные parquet и json без чтения строк): схема, число строк, `T4K3.MON.full.h22.s{42,43,44}.json` против `T3c11.M22.h22.s{42,43,44}.json`; sha256 по байтам файла
EXPECT: cfg M22, тот же spec и data_sha; шаги 2017–2026; три зерна; sha в `window.py` равен sha по байтам
EVIDENCE: схема (date ns, ticker, rv, f), 39577 строк, 1 row group у каждого из трёх файлов; s42: stage_cfg и spec совпали с `T3c11.M22` dev, data_sha f40fe3fb…867d оба, `dev_rows_bitwise` 21097 = число строк dev-ряда, шаги 2017–2026, число обучающих строк шагов 2017–2020 и n_trees совпали; sha256 s42 `ad986154…8084e3`, s43 `a2892407…76b9b0`, s44 `30167c32…73ed2fe5` — в `window.py:15–17` (полностью)

## G7 — DOPOLNENIE.md: у каждого звена файл:строка; календарь на остановке торгов закреплён тестом
CHECK: РУЧНОЙ — сверка таблиц DOPOLNENIE.md с `cat -n`; `python3 -m pytest tests/test_gl3v_lgbm_h22g_cal.py -q`
EXPECT: каждая строка таблицы с файлом:строкой и тестом; тесты зелёные
EVIDENCE: номера строк сверены по `grep -n`/`cat -n` (frame, window, run, gate, vorota, devequal, cal, market); `test_gl3v_lgbm_h22g_cal.py` — 6 passed

## G8 — реальные данные после 30.12.2021 не читались; `--check` ничего не пишет; неизвестный флаг — отказ без записи
CHECK: РУЧНОЙ — журнал команд листа; тесты `test_gate_end_to_end_known_answer_files_and_check_reads_only`, `test_check_mutant_that_writes_is_caught_by_tree_snapshot`, `test_cli_unknown_flag_or_candidate_refused_without_any_write`
EXPECT: на реальных данных — только `--dev-equal` (предикат ≤ 31.12.2021), `--sha`, `--gate` без строки (отказ до чтения); у файлов full — схема, число строк, sha256 по байтам, json-метаданные
EVIDENCE: подтверждено; из метаданных на экран попали число строк full (39577) и даты шагов json MON (max_date 2026-01-12, годы шагов) — раскрыто в отчёте; календарь `data/calendar/*.csv` читался только заголовок (head -2: первая строка данных 2014); тесты — passed

## G9 — пакеты `lgbm_h22a`, `lgbm_h22c`, `lgbm_h22f`, их тесты и VOROTA.csv не изменены
CHECK: `git status --short models_v2/gl3v/lgbm_h22a models_v2/gl3v/lgbm_h22c models_v2/gl3v/lgbm_h22f tests/test_gl3v_lgbm_h22a* tests/test_gl3v_lgbm_h22c* tests/test_gl3v_lgbm_h22f* docs/plany/lgbm/VOROTA.csv`
EXPECT: пусто
EVIDENCE: пусто (rc 0)
