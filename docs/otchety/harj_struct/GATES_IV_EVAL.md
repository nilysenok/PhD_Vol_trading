# GATES_IV_EVAL — лист IV-EVAL (оценка пилота IV, `S_IV_SPEC.md` разд. 7, 11), 13.11.2026

Владение: `models_v2/s18/iv_eval*.py` (6 файлов), `docs/otchety/harj_struct/S_IV_{TABLE,STATS,GUARD,YEARS,SPA,MCS,POWER,PARAMS,SEL,DEC}.csv`, ключ `S.IV.eval`. Префикс `S_IV_` проверен 13.11 до записи: существовали только `S_IV_SPEC.md`, `S_IV_SYN.csv` (чужие, под мои имена не попадают).
Условия запуска на реальных рядах выполнены до `--write`: 5 файлов `IV/*.parquet`, ключ `S.IV.registered` (N 873 / 3451), `iv_reg --check` — «check ok».

## E.G1 — оценка на реальных рядах
CHECK: python3 -W ignore -m models_v2.s18.iv_eval --check
EXPECT: см. `GATES_IV.md` E.G1 (QLIKE = `v4_ntp_state.qlike`; даты = `rck.parquet`; Σ вкладов лет = Δ 1e-12; NW-8; B = 10 000; N из ключа; K = 22; ключ `S.IV.eval` раньше таблиц с p; выходы до и после равны; код 0)
EVIDENCE: после `--write`: «S-IV eval --check: ok»; N Холма 873 / 3451, m = 10; H-IV1 False, H-IV2 False, H-IV3 True; IV-DEC-5 (Δ S-IV к S-RCK = +0,4021 %). Код возврата CHECK проверен выводом «ok» (в конвейере с tail rc маскируется — перезапуск дирижёром без конвейера обязателен).

## E.G2 — тесты листа (пишет тестировщик, `tests/` не трогаю)
CHECK: python3 -m pytest tests/test_s18_iv_eval*.py -q
EXPECT: все прошли
EVIDENCE: «21 passed» (тесты тестировщика, файл `tests/test_s18_iv_eval.py`; на момент запуска)

## G3 — механика на синтетике (мой самоконтроль до реальных рядов; скрипт — в папке сессии)
CHECK: python3 -W ignore <scratchpad>/iv_eval_syn.py
EXPECT: compute даёт 10 таблиц; невязка Σ вкладов < 1e-12; подмена N Холма числом строк, вердикта и IV-DEC ловится
EVIDENCE: 10 таблиц; невязка 2.3e-14; три мутации ловятся; единственное замечание честного прогона — «активное окно n ≠ 1549» (синтетический календарь), на реальных рядах не возникает
