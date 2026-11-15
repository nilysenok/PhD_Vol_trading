# GATES — W1 роль S (статистик, единый оценщик), arhitektor, 15.11.2026 (время по `date`: план 14:46:19, поправка П1 14:53:14, гейты 14:59)

`<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1/stat`

## G1 — план записан до любых результатов волны
CHECK: `find data/regen/harj_struct/W1 -name "*.parquet"` (число) и `grep -c '"S.W1' docs/otchety/harj_x1/CHECKPOINT.json`
EXPECT: 0 прогнозов волны и 0 ключей `S.W1.*` на момент записи плана и поправки П1
EVIDENCE: 14:58:32 — `find … | wc -l` → 0; `grep -c '"S.W1'` → 0 (rc 1 у grep при нуле совпадений); план — `W1_STAT_PLAN.md`, sha256 `e59caa0fc88aba293c2a35619fd4049701d47bd03318b78cb4413a747536b56e`

## G2 — семейство, тесты, Холм (N, резерв, № 178), «подтверждено», компенсация, статусы, колонки сводной — в плане
CHECK: РУЧНОЙ — содержание текста; разделы 3–10 и П1 `W1_STAT_PLAN.md`
EXPECT: каждый пункт поручения роли S п. 1 имеет раздел
EVIDENCE: семейство — разд. 3 и П1; DM/бутстрап/SPA — разд. 4; Холм и резерв 8 × 6 (N 933 / 3571), функция для `w1_reg` — разд. 5; «подтверждено» — разд. 6; компенсация — разд. 8; статусы — разд. 9; колонки — разд. 10

## G3 — `--self-test`: известные ответы на синтетике и реальные контроли
CHECK: `W1_TMP=<sp> OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.s18.w1_eval --self-test`
EXPECT: rc 0, последняя строка `W1 eval --self-test: ok`; отказы входов 9 из 9; QLIKE контролей = пакету
EVIDENCE: rc=0; «self-test: отказы входов 9 из 9»; «реальные контроли (только чтение) S-RCK 0.215027, S-RCD 0.214841, X1 0.216427, W5-G 0.215477, K1 0.243685, K2 0.218812, K3 0.219520»; «W1 eval --self-test: ok» (14:59:16, вывод `<sp>/selftest.out`)

## G4 — self-test не слеп: мутанты в памяти роняют его
CHECK: `cd <sp> && W1_TMP=$PWD OMP_NUM_THREADS=1 python3 -W ignore mut.py`
EXPECT: m1–m5 «ПОЙМАН», контроль без мутации «НЕ ПОЙМАН»
EVIDENCE: m1 N = максимум по ключам → ПОЙМАН (4); m2 Холм N = число строк → ПОЙМАН (4); m3 выброшен период 2019 → ПОЙМАН (SystemExit); m4 frame без проверок → ПОЙМАН (3); m5 m волны = 2 → ПОЙМАН (1); контроль → НЕ ПОЙМАН

## G5 — `--check` на боевом дереве только читает и проходит без команд; `--team` без регистрации отказывает
CHECK: `python3 -W ignore -m models_v2.s18.w1_eval --check`; `… --team A`
EXPECT: rc 0 «нет команд…», «--check: ok»; `--team A` rc 1 «нет S.W1.A.registered …»; в `W1/A/` нет EVAL_*
EVIDENCE: rc=0 «нет команд с таблицами или ключом оценки / W1 eval --check: ok»; `--team A` rc=1 «нет S.W1.A.registered с n, n_base, n_wide, n_wide_base, rows, ids — оценка отказана»; `ls W1/A` → CARD.md GATES.md REG.json RISKS.md

## G6 — боевой `--commit` не запускался, CHECKPOINT и ALL_TRIALS не тронуты
CHECK: `shasum -a 256 docs/otchety/harj_x1/CHECKPOINT.json docs/otchety/harj_x1/ALL_TRIALS.csv`; `grep -c '"S.W1' …/CHECKPOINT.json`
EXPECT: ключей `S.W1.*` нет; сводной `W1_SUMMARY.csv` нет
EVIDENCE: CHECKPOINT `9675610784b7…031d`, ALL_TRIALS `260acebc2047…b0a`; ключей `S.W1` 0; `W1_SUMMARY.csv` отсутствует

## ABANDON
нет

## Реестр
закрыто 6 из 6 (G2 — ручной); ABANDON: 0; pending: 0
