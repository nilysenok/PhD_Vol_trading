# GATES_TA_REG_T — тестировщик листа TA-REG/RUN (Ж-269), 14.11.2026

Файлы: `tests/test_s18_ta_reg_h.py`, `test_s18_ta_reg.py`, `test_s18_ta_reg_mut.py`, `test_s18_ta_run_h.py`, `test_s18_ta_run.py`, `test_s18_ta_run_mut.py`. Всё через tmp; боевые `ALL_TRIALS.csv`, `CHECKPOINT.json`, `rck.parquet`, `TA/` — фикстура `untouched` (sha до/после).

## T1 — тесты на коде автора
CHECK: python3 -m pytest tests/test_s18_ta_reg*.py tests/test_s18_ta_run*.py -q -p no:cacheprovider
EXPECT: все прошли
EVIDENCE: 125 passed in 9.99s

## T2 — TA-M13 (реестр после прогноза; без S.TA.SYN; запись до отказа; № 174)
CHECK: pytest tests/test_s18_ta_reg_mut.py -k "m13 or class_174" -q
EXPECT: мутанты any_parquet, outs_without_{ta,tac,tax,tap}, dup_id, key_exists, no_syn, bad_format, запись-до-отказа, base_n-после-записи — детектор непуст
EVIDENCE: проходят в составе T1 (детектор на честном модуле пуст, на мутанте непуст)

## T3 — TA-M7 (S-RCK перезаписан/пересчитан; sha rck до любой записи)
CHECK: pytest tests/test_s18_ta_run_mut.py -q
EXPECT: мутанты rck_sha_differs, rck_change_not_noticed, rck_recomputed_by_run, ta1_nest_check_off, TA1 не боевым путём, 6 мутаций nest_bad (pi/X1/F не сверены, allclose вместо побитно, rv, даты) — пойманы
EVIDENCE: проходят в составе T1

## T4 — TA-M10 (`--check` пишет)
CHECK: pytest tests/test_s18_ta_reg_mut.py -k m10 -q
EXPECT: пишущая `check` видна снимком; сторож `--check` модуля даёт код 1 и «TA-M10» (мутант как скрипт)
EVIDENCE: проходят в составе T1

## T5 — № 164/174 (по id, не по позиции), № 178 (N своего ключа)
CHECK: pytest tests/test_s18_ta_reg_mut.py -k "foreign_tail or own_key" -q
EXPECT: мутант `cur.tail(4)` ловится; свой ключ в базе N — ловится
EVIDENCE: проходят в составе T1

## Не покрыто / оговорки
- Боевой `ta_run --check` / `ta_run_chk` (R.G2 CHECK на реальных данных) тестами не гоняется — реальная RV и rck не читаются; вложение проверено на синтетическом rck побитно (1 ulp).
- В `TA/` на момент проверки уже лежат 4 боевых parquet и 4 строки в реестре (09:54, не мои): тесты их не читают и не пишут.
- Допуск в CHECKPOINT читается по ключам a, b, c, admitted (а не a, v, как у AM) — тесты привязаны к этому.
