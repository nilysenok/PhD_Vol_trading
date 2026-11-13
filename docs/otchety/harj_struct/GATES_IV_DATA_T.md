# GATES_IV_DATA_T — тесты листа IV-DATA (тестировщик), 13.11.2026

Задание: `docs/zadaniya/2026-11-13_iv_leaf_testy.md`; спецификация `S_IV_SPEC.md` разд. 2–5, 9, 11; гейты листа `GATES_IV.md` (D.G1–D.G3). Код автора (`models_v2/s18/iv_data.py`, `iv_data_chk.py`) не правился. Мутации — копии `iv_data.py` в scratchpad `iv_mut_data/` (ROOT зафиксирован на репозиторий), подключаются `IV_DATA_PATH` (тесты берут модуль и CLI из копии).
Владение: `tests/test_s18_iv_data.py`, `_pit.py`, `_h.py`; этот файл. Тесты ничего не пишут в `data/`, `docs/`, реестр, CHECKPOINT.

## T1 — тесты на коде автора
CHECK: python3 -m pytest tests/test_s18_iv_data*.py -q
EXPECT: все прошли
EVIDENCE: 35 passed in 4.38s (код 0)

## T2 — IV-M3: φ дня t⁺ вместо d (a: все φ сдвинуты на строку; b: φ4 из следующей сессии)
CHECK: IV_DATA_PATH=<scratchpad>/iv_mut_data/iv_data_m3a.py (и m3b) python3 -m pytest tests/test_s18_iv_data*.py -q
EXPECT: падают тесты PIT и эталонной сверки
EVIDENCE: m3a — 21 failed, 14 passed (PIT ×15, положительный контроль ×5, test_phi_equals_independent_reference_section4); m3b — 9 failed (PIT для kinds all/feat, feat-3, эталон, nonfinite feat-c_m)

## T3 — IV-M5: F0 не `rck.F` побитно
CHECK: IV_DATA_PATH=…/iv_data_m5a.py (y_f0 через float32) и …/iv_data_m5b.py (φ1 из w5g.F) python3 -m pytest tests/test_s18_iv_data*.py -q
EXPECT: падает тест F0 побитно / сверка φ1
EVIDENCE: m5a — 1 failed (test_f0_and_rv_equal_rck_bitwise_iv_m5); m5b — 4 failed (эталон φ, test_phi1_uses_f0_of_rck_not_other_column, положительный контроль rck-0, nonfinite rck-F)

## T4 — IV-M9: `--check` пишет файл
CHECK: IV_DATA_PATH=…/iv_data_m9.py python3 -m pytest tests/test_s18_iv_data*.py -q
EXPECT: падает тест «--check / --check-pit только читают»
EVIDENCE: 2 failed (test_cli_check_reads_only_and_exit_zero_iv_m9[--check], [--check-pit]); маркер мутанта удалён

## T5 — нефинитный признак: подстановка (ffill/bfill) вместо отказа
CHECK: IV_DATA_PATH=…/iv_data_nan.py python3 -m pytest tests/test_s18_iv_data*.py -q
EXPECT: падает тест отказа SystemExit
EVIDENCE: 6 failed (все test_nonfinite_feature_refuses_not_fills)

## Оговорки
- Подмена источников в PIT-тестах — `pandas.read_parquet` по имени файла + `cm_feat.load_feat` + `x1_w3_core.load`; положительный контроль (порча строки d меняет φ) подтверждает, что подмена действует. Реализация с иным способом чтения (например, прямой pyarrow) сделает PIT-тест пустым, но положительный контроль упадёт.
- Снимок файлов исключает `GATES_*.md` (авторы правят параллельно).
- IV-M3 в `iv_data_chk --check-pit` (CLI) не мутировался отдельно: покрыт тестами по данным.

Закрыто 5 из 5.
