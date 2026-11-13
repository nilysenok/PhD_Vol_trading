# GATES_IV_RE_T — тестировщик листов IV-REG/RUN и IV-EVAL (`docs/zadaniya/2026-11-13_iv_re_testy.md`, 13.11.2026)

Тесты — на копиях реестра и CHECKPOINT в tmp и на синтетическом мире (`tests/iv_eval_world.py`); боевые `ALL_TRIALS.csv`, `CHECKPOINT.json`, `IV/*.parquet` не пишутся (mtime CHECKPOINT 03:02 не менялся за время прогонов тестов). Мутации — подложенные реализации внутри тестов.

## T1 — тесты реестра и прогона
CHECK: python3 -m pytest tests/test_s18_iv_reg*.py -q
EXPECT: все прошли
EVIDENCE: 51 passed (13.11, 03:08)

## T2 — тесты оценки
CHECK: python3 -m pytest tests/test_s18_iv_eval*.py -q
EXPECT: все прошли
EVIDENCE: 58 passed in 76 s (13.11, 03:09)

## T3 — отказы реестра до первой записи (выходы IV; id есть; ключ есть; нет `S.IV.SYN`; чужой формат) — реестр и CHECKPOINT прежние
CHECK: python3 -m pytest tests/test_s18_iv_reg.py -q -k "refused"
EXPECT: все прошли
EVIDENCE: 10 passed

## T4 — допуск не пройден: «не запускалось», N не растёт; пройден: +5 / +10
CHECK: python3 -m pytest tests/test_s18_iv_reg.py -q -k "admission"
EXPECT: все прошли
EVIDENCE: 2 passed (плюс test_admitted_registers…, test_n_follows… — в T1)

## T5 — по id, prior_sha256, слияние ключа, `check` читает
CHECK: python3 -m pytest tests/test_s18_iv_reg.py -q -k "by_id or prior or merge or readonly"
EXPECT: все прошли
EVIDENCE: 4 passed

## T6 — `iv_run`: отказ без допуска / регистрации / при красном `iv_reg.check`; вложение
CHECK: python3 -m pytest tests/test_s18_iv_reg_run.py -q
EXPECT: все прошли
EVIDENCE: 12 passed

## T7 — мутации IV-M14, IV-M9 (реестра)
CHECK: python3 -m pytest tests/test_s18_iv_reg_mut.py -q
EXPECT: все прошли
EVIDENCE: 15 passed

## T8 — оценка: известные ответы QLIKE, Δ, формулировки, отказы `load_inputs`
CHECK: python3 -m pytest tests/test_s18_iv_eval.py -q
EXPECT: все прошли
EVIDENCE: 21 passed

## T9 — Холм: N из `S.IV.registered`, m = 10 (IV-M8, № 103, № 178)
CHECK: python3 -m pytest tests/test_s18_iv_eval_holm.py -q
EXPECT: все прошли
EVIDENCE: 12 passed

## T10 — IV-DEC из таблиц, пороги, Σ вкладов; ключ до таблиц, подмена числа, `--check` читает
CHECK: python3 -m pytest tests/test_s18_iv_eval_dec.py tests/test_s18_iv_eval_key.py -q
EXPECT: все прошли
EVIDENCE: 17 + 8 passed

Закрыто 10 из 10.
