# GATES — W3 роль S (статистик, план W3 и `--wave W3` оценщика), arhitektor, 16.11.2026 (по `date`: план 03:14:11, проверки 03:20)

`<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w2/s`

## G1 — план записан до любых регистраций и результатов W3
CHECK: `find data/regen/harj_struct -path '*W3*' -name '*.parquet' | wc -l`; `grep -c '"S.W3' docs/otchety/harj_x1/CHECKPOINT.json`
EXPECT: 0 и 0
EVIDENCE: 03:12:33 — каталогов W3 нет; 03:14:11 и 03:20:39 — 0 рядов, 0 ключей `S.W3` (в `docs/…/W3/K…N/` только `RISKS.md`). sha плана `d24115ae45304e6e1822acdb21a1ed259ae1e83e51e2292f73175c86c02aa2c9`; строка `W3-N: base_n=981 base_nw=3667 res=24 res_w=48 rmax=6` — 1 совпадение `grep -c "^W3-N: …$"`

## G2 — содержание плана покрывает поручение (Ж-278, сообщение координатора)
CHECK: РУЧНОЙ — текст `W3_STAT_PLAN.md`
EXPECT: каждый пункт имеет раздел
EVIDENCE: база 981 / 3667, резерв 6 × 4, N 1005 / 3715, `w3_n`, строка `W3-N:` — разд. 5; K/L/M/N и их абляции, амплитуды M с тождеством — разд. 2; H-XK2/H-XK3 как в W2, W1-A справочно — разд. 3; остальное — ссылкой на W2 разд. 4–11

## G3 — W1 и W2 не изменены
CHECK: `… --check` (W1) и diff с `<sp>/check_w1_before.out`; sha таблиц W1 против `<sp>/sha_w1_final.txt`; `… --self-test` (W1) и `… --wave W2 --self-test` против сохранённых выводов; `pytest -q tests/test_s18_w1_eval_roles.py`
EXPECT: rc 0, выводы побайтно равны, sha равны, 7 passed
EVIDENCE: rc_w1check=0 «W1_CHECK_SAME»; «W1_TABLES_EQUAL»; rc_w1st=0 «W1_SELFTEST_SAME»; rc_w2=0 «W2_SELFTEST_SAME»; «7 passed in 0.34s»; `--wave W2 --check` ok

## G4 — `--wave W3 --self-test`
CHECK: `W1_TMP=<sp> OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.s18.w1_eval --wave W3 --self-test`
EXPECT: rc 0, «W3 eval --self-test: ok», отказы / приём 17 из 17
EVIDENCE: rc=0; «self-test W3: отказы / приём входов 17 из 17»; «W3 eval --self-test: ok» (`<sp>/selftest_w3.out`)

## G5 — W3 self-test не слеп
CHECK: `W1_TMP=<sp> OMP_NUM_THREADS=1 python3 -W ignore <sp>/mut_w3.py "$PWD"`
EXPECT: w1–w5 «ПОЙМАН», контроль «НЕ ПОЙМАН»
EVIDENCE: w1 тождество амплитуды снято → ПОЙМАН; w2 N = 981 → ПОЙМАН; w3 архивная абляция K → ПОЙМАН; w4 амплитуда 1 вне семейства → ПОЙМАН (IndexError); w5 допуск 1e-6 → ПОЙМАН; контроль → НЕ ПОЙМАН

## G6 — боевое дерево: `--wave W3 --check` только читает; `--team` без регистрации отказывает
CHECK: `… --wave W3 --check`; `… --wave W3 --team K`
EXPECT: «W3 eval --check: ok»; rc 1 «нет S.W3.K.registered …»
EVIDENCE: «W3 eval --check: ok»; rc=1 «нет S.W3.K.registered с n, n_base, n_wide, n_wide_base, rows, ids — оценка отказана»

## ABANDON
нет

## Реестр
закрыто 6 из 6 (G2 — ручной); ABANDON: 0; pending: 0
