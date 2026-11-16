# GATES — W2 роль S (статистик, план W2 и `--wave W2` оценщика), arhitektor, 16.11.2026 (по `date`: план v1 02:31:11, v2 (Ж-276) 02:36:57, строка W2-N 02:45:58, поправка Ж-277 02:52:11)

`<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w2/s`

## G1 — план (v1, v2, строка W2-N, поправка Ж-277) записан до любых регистраций и результатов W2
CHECK: `find data/regen/harj_struct -path '*W2*' -name '*.parquet' | wc -l`; `grep -c '"S.W2' docs/otchety/harj_x1/CHECKPOINT.json`
EXPECT: 0 и 0 при каждой записи
EVIDENCE: 02:30:01, 02:31:11, 02:37:05, 02:45:58, 02:52:11 — 0 parquet, 0 ключей `S.W2` (grep rc 1 при нуле). v1 sha `8906369cc833…5f6c` (копия `<sp>/W2_STAT_PLAN_v1.md`); итог sha `429d106c08b558636def64739a55b5e2923d30a4cf20a886c102611b851af78e`

## G2 — содержание плана покрывает поручение S п. 1, Ж-276 (сообщение координатора) и Ж-277
CHECK: РУЧНОЙ — текст `W2_STAT_PLAN.md`
EXPECT: каждый пункт имеет раздел
EVIDENCE: база 933 / 3571, резерв 12 × 4, единый N 981 / 3667, `w2_n`, строка `W2-N:` — разд. 5; G/H/I/J — разд. 2–3; взаимодействие и тождество в базе 00 — разд. 3; блоки и решение J — разд. 7; W1-A справочно + ориентиры — разд. 3; абляции `off`/`retrain` — разд. 2; пять вариантов I — разд. 2–3; запуски — разд. 4а; пять статусов — разд. 9; сводная — разд. 10; K2/K3 в семействе и чтение на 10 % — разд. 3а; версии — разд. 0

## G3 — W1 не изменён: `--check` W1 rc 0, вывод и sha таблиц W1 до/после равны (на итоговом коде)
CHECK: `python3 -W ignore -m models_v2.s18.w1_eval --check > <sp>/check_w1_after2.out`; `diff <sp>/check_w1_before.out <sp>/check_w1_after2.out`; `shasum -a 256` W1 EVAL_* и W1_SUMMARY против `<sp>/sha_before.txt`
EXPECT: rc 0; diff пуст; sha равны
EVIDENCE: rc=0; «SAME_OUTPUT»; «W1_TABLES_EQUAL» (21 файл W1). Поле `code` в ключах `S.W1.*.eval` теперь ≠ sha текущих `w1_eval*.py` (ключ фиксирует код на момент записи; `--check` сверяет выходы)

## G4 — `--self-test` W1 и тест ролей W1 (итоговый код)
CHECK: `W1_TMP=<sp> OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.s18.w1_eval --self-test`; `python3 -m pytest -q tests/test_s18_w1_eval_roles.py`
EXPECT: «W1 eval --self-test: ok»; 7 passed
EVIDENCE: «W1 eval --self-test: ok» (отказы 9 из 9, контроли = пакету — первый прогон); «7 passed in 0.39s»

## G5 — `--wave W2 --self-test` (итоговый код)
CHECK: `W1_TMP=<sp> OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.s18.w1_eval --wave W2 --self-test`
EXPECT: rc 0, «W2 eval --self-test: ok», отказы 15 из 15, реальный W1-A1 QLIKE 0.213957
EVIDENCE: rc=0; «отказы входов 15 из 15»; «реальный W1-A1 (только чтение) QLIKE 0.213957»; «W2 eval --self-test: ok» (`<sp>/selftest_w2c.out`); повтор до Ж-277 побайтно равен (`selftest_w2.out` / `selftest_w2b.out`)

## G6 — W2 self-test не слеп: мутанты в памяти роняют его
CHECK: `W1_TMP=<sp> OMP_NUM_THREADS=1 python3 -W ignore <sp>/mut_w2.py "$PWD"`
EXPECT: m1–m12 «ПОЙМАН», контроль «НЕ ПОЙМАН»
EVIDENCE: `<sp>/mut_w2b.out` (итоговый код): m1 N 973 → ПОЙМАН (SystemExit); m2 знак взаимодействия → ПОЙМАН; m3 блоки по 100 → ПОЙМАН; m4 лучший seed → ПОЙМАН; m5 m волны 12 → ПОЙМАН; m6 Холм N = строки → ПОЙМАН; m7 архивная абляция H → ПОЙМАН; m8 нет замечания о переобучении → ПОЙМАН; m9 W1-A вне справочных → ПОЙМАН. m10 (K2/K3 вне семейства) уронил прогон IndexError — self-test дополнен явной проверкой, `<sp>/mut_w2c.out`: m10 → ПОЙМАН (KeyError в цикле), m11 «лучше обоих» при одном → ПОЙМАН, m12 поправка подменена номиналом → ПОЙМАН, контроль → НЕ ПОЙМАН. Итоговый `--wave W2 --self-test` после дополнения — ok (03:00)

## G7 — боевое дерево: `--wave W2 --check` только читает; `--team` без регистрации отказывает; `--commit` не запускался
CHECK: `… --wave W2 --check`; `… --wave W2 --team I`; `grep -c '"S.W2' …/CHECKPOINT.json`
EXPECT: rc 0 «нет команд…» / «W2 eval --check: ok»; `--team I` rc 1; ключей `S.W2` 0, `W2_SUMMARY.csv` нет
EVIDENCE: rc=0 «нет команд с таблицами или ключом оценки / W2 eval --check: ok»; `--team I` rc=1 «нет S.W2.I.registered …»; ключей 0; `W2_SUMMARY.csv` нет

## ABANDON
нет

## Реестр
закрыто 7 из 7 (G2 — ручной); ABANDON: 0; pending: 0
