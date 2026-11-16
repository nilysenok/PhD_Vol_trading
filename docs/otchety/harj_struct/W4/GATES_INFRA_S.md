# GATES — W4 роль S (план W4 и волны из машинных строк плана в оценщике), arhitektor, 16.11.2026 (по `date`: план 04:25:12, проверки 04:32)

`<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w2/s`

## G1 — план записан до регистрации и любой диагностики пары A/K
CHECK: `grep -c '"S.W4' docs/otchety/harj_x1/CHECKPOINT.json`; `find data/regen/harj_struct -path '*W4*' | wc -l`
EXPECT: 0 и 0
EVIDENCE: 04:25:12 и 04:32:26 — 0 ключей, 0 файлов (в `docs/…/W4/O/` только `RISKS.md`). sha плана `c8c098373882e6d67523403cff8689fb00dcc90cf87b730b6b81577330d9b627`; строки `W4-N:`, `W4-TEAMS:`, `W4-SAVED:`, `W4-OPT:` — по 1

## G2 — содержание (Ж-279 п. 10, сообщение координатора)
CHECK: РУЧНОЙ — текст `W4_STAT_PLAN.md`
EXPECT: каждый пункт имеет раздел
EVIDENCE: база 1005 / 3715, резерв 6, N 1011 / 3727, машинные строки — разд. 5; варианты и роли — разд. 2; семейство (50/50 к A и K, постоянный к 50/50, main к постоянному и к контролю, K2/K3 на 10 %; A, K, S-RCK, S-RCD справочно) — разд. 3

## G3 — W1–W3 не изменены
CHECK: `--wave W1|W2|W3 --check` и diff с `<sp>/w4/check_W*_before.out`; sha таблиц W1–W3 против `<sp>/w4/sha_before.txt`; `--self-test` W1–W3 против прежних выводов; `pytest -q tests/test_s18_w1_eval_roles.py`
EXPECT: rc 0, выводы равны, sha равны (кроме записей координатора), 7 passed
EVIDENCE: rc 0 и «W1/W2/W3_CHECK_SAME»; все EVAL_* W1–W3, CHECKPOINT, ALL_TRIALS равны; `W2_SUMMARY.csv` изменился строкой координатора 04:28:23 (H, «проверено»), не прогоном проверок; «W1/W2/W3_ST_SAME»; «7 passed»

## G4 — `--wave W4 --self-test`
CHECK: `W1_TMP=<sp> OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.s18.w1_eval --wave W4 --self-test`
EXPECT: rc 0, разбор плана 6 из 6, отказы 10 из 10, реальные W1-A 0.213957 и W3-K1 0.214039, «ok»
EVIDENCE: rc=0; «разбор плана — отказы 6 из 6»; «отказы входов 10 из 10»; «реальный W1-A … 0.213957», «реальный W3-K1 … 0.214039»; «W4 eval --self-test: ok»

## G5 — self-test W4 не слеп
CHECK: `W1_TMP=<sp> OMP_NUM_THREADS=1 python3 -W ignore <sp>/mut_w4.py "$PWD"`
EXPECT: v1–v4 «ПОЙМАН», контроль «НЕ ПОЙМАН»
EVIDENCE: v1 S-RCK в семействе → ПОЙМАН (ValueError); v2 проверка базы снята → ПОЙМАН; v3 `vs` не даёт строк → ПОЙМАН; v4 N без резерва → ПОЙМАН; контроль → НЕ ПОЙМАН

## G6 — боевое дерево: только чтение и отказы
CHECK: `--wave W4 --check`; `--wave W4 --team O`; `--wave W5 --check`
EXPECT: «W4 eval --check: ok»; rc 1 «нет S.W4.O.registered»; rc 1 «волна W5 не объявлена»
EVIDENCE: как ожидалось (04:32:26)

## ABANDON
нет

## Реестр
закрыто 6 из 6 (G2 — ручной); ABANDON: 0; pending: 0
