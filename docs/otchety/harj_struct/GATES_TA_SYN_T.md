# GATES_TA_SYN_T — тестировщик листа TA-SYN (14.11.2026; `S_TA_SPEC.md` разд. 5, 10; `GATES_TA.md` Y.G1–Y.G5)

Схема: предикаты `tests/test_s18_ta_syn_p.py`, `test_s18_ta_syn_p2.py` возвращают список замечаний. Честный тест (`test_s18_ta_syn_chk.py`, `test_s18_ta_syn.py`) требует пустой список на коде автора; мутационный (`test_s18_ta_syn_mut.py`) строит копию модуля автора в памяти с точечной заменой (число вхождений проверяется) и требует непустой список с названной причиной. Эталоны (истина, e, g) написаны заново (`test_s18_ta_syn_h.py`, проверены против `ta_core.recurse` в `test_s18_ta_syn_oracle.py`). Тесты ничего не пишут в `data/`, `docs/`, `CHECKPOINT.json`.

## T1 — тесты проходят на коде автора
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_syn.py tests/test_s18_ta_syn_oracle.py tests/test_s18_ta_syn_chk.py tests/test_s18_ta_syn_mut.py -q -p no:warnings
EXPECT: все прошли (полный допуск R = 200 — под `TA_SLOW=1`; `check_rules` — после появления `S_TA_SYN.csv`)
EVIDENCE: 44 passed, 1 skipped in 33.22s (skipped — `TA_SLOW`); см. T7

## T2 — TA-M8 (синтетика над реальной RV): `inputs(True)`; Y := X["rv"] перед рекурсией
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_syn_mut.py -q -p no:warnings -k m8
EXPECT: оба теста проходят = мутанты пойманы (сообщения «inputs() с аргументом», «read_parquet читает rv», «X['rv']»)
EVIDENCE: входит в 44 passed (T1); ловят `bad_iso` (AST, перехват `pd.read_parquet`, отравленная X["rv"] = NaN); честная версия — `test_synthetic_does_not_read_real_rv`

## T3 — TA-M10 (`--check` пишет): запись из `check_truth` в наблюдаемый каталог; `run` без сравнения sha256
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_syn_mut.py -q -p no:warnings -k m10
EXPECT: пойманы; на мутанте файл `w.txt` действительно записан (мутант не пустой); честные `check_truth`, `check_iso` — снимок S_TA_SYN.csv, CHECKPOINT, ALL_TRIALS, TA/ до и после равен
EVIDENCE: входит в 44 passed (T1); честная версия — `test_run_notices_write_and_check_truth_is_read_only`

## T4 — TA-M14 (проверка минует `ta_core.series` / `ta_syn.run` / `ta_syn.admit`)
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_syn_mut.py -q -p no:warnings -k m14
EXPECT: три теста пойманы (повтор без `series`; `admit` через `one` мимо `run`; `check_syn` без `admit`)
EVIDENCE: входит в 44 passed (T1); честные — `test_rep_goes_through_ta_core_series_on_Y_of_truth`, `test_rules_k_before_procedure_R_200_thresholds_admit_through_run`, `test_check_syn_clean_on_consistent_files_and_flags_tampering`

## T5 — TA-M17 (разрыв g, знак e, e(F*) = 0)
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_syn_mut.py -q -p no:warnings -k m17
EXPECT: пойманы: g с выбранным α вместо α*; e со знаком «минус»; e(F*) ≠ 0; α* ≠ 0,05
EVIDENCE: входит в 44 passed (T1); честные — `test_truth_gaps_and_e_measure_known_answers`, `test_s18_ta_syn.py` (истина против эталона, F с α* = F* побитно для TA1/TA/TAC при k = 1 и 4)

## T6 — TA-M18 (k по выходу процедуры, R ≠ 200, пороги)
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_syn_mut.py -q -p no:warnings -k m18
EXPECT: пойманы: k по выходу процедуры; R = 100; порог k 0,007 и k_bound без «4»; пороги допуска 0,13 / −0,13 и нестрогое Δe(TA − TAP) ≤ 0
EVIDENCE: входит в 44 passed (T1); честные — `test_plan_g_and_q_or_equal_independent_formulas`, `test_rules_k_before_procedure_R_200_thresholds_admit_through_run`

## T7 — полный допуск R = 200 (TA_SLOW=1): R = 200 в строках, admitted выведен из частей, снимок файлов не изменился
CHECK: TA_SLOW=1 python3 -W ignore -m pytest tests/test_s18_ta_syn_chk.py -q -p no:warnings -k full_admission
EXPECT: passed
EVIDENCE: 1 passed, 10 deselected in 190.36s (admit() на R = 200, 2 процесса, 14.11 ~09:50)

## ABANDON
нет

## Реестр
закрыто 7 из 7; ABANDON: 0 (оговорка: Y.G1 на записанных `S_TA_SYN.csv` и ключе `S.TA.SYN` не проверялась — их ещё нет; `check_rules` на CSV — тест с skipif до записи)
