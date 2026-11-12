# GATES — S-B10-EVAL-1 (таблицы, статистика, решение), 12.11.2026

Исполнитель: kodir. Блок Ж-260 (+ дополнение дирижёра Ж-261: контрасты — в STATS). Тесты E1.G2 пишет тестировщик.

## E1.G1 — оценка
CHECK: `python3 -W ignore -m models_v2.s18.b10_eval --check`
EXPECT: QLIKE = `v4_ntp_state.qlike` на 2198 датах (без обрезки); sha D_M у рядов Б10, S-RCD, S-RCK; Σ вкладов лет = Δ (1e-12); NW-8; B = 10 000; Холм N = 863 / 3431 из `S.B10.registered`, m = 10; H-B10a/b/R, наборы А, Б, A-B10, B10-DEC выведены из таблиц; S-RCK, S-RCD, W5-G, X1 = `S_RCD_TABLE.csv` (абс. ≤ 1e-12); ключ `S.B10.eval` раньше таблиц с p; выходы до и после равны
EVIDENCE: pending (ключ и таблицы пишутся командой `--write` после появления `S_B10_NULL.csv`; расчёт в памяти и независимая проверка — без замечаний: problems = [])

## E1.G2 — pytest
CHECK: `python3 -m pytest tests/test_s18_b10_eval*.py -q`
EXPECT: все прошли
EVIDENCE: pending (дирижёр, после тестов тестировщика)
