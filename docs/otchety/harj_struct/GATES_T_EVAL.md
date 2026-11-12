# GATES — S-T-EVAL (оценка пяти рядов N1.6 на D_M), kodir, 12.11.2026

Спецификация: `S_T_SPEC.md` разд. 9, 11.4. Задание: `docs/zadaniya/2026-11-12_t_eval_kodir.md`. E.G2 (pytest) закрывает дирижёр.
Выходы переименованы S_T_* → S_TL_* (конфликт с этапом Ж-256, решение дирижёра класса C): `docs/otchety/harj_struct/S_TL_{TABLE,STATS,GUARD,CONC,YEARS,SPA,MCS,POWER,PARAMS,SEL,DEC}.csv`.

## E.G0 — вход: пять рядов T, ключ `S.T.registered`, регистрация проходит
CHECK: python3 -W ignore -m models_v2.s18.t_reg --check
EXPECT: check ok: строк 5; N 868 / N_wide 3441
EVIDENCE: «check ok: строк 5; registered_at ['12.11.2026 22:13:29']; parquet в T: 5; N 868 / N_wide 3441», код 0 (после переименования)

## E.G1 — оценка: QLIKE = `v4_ntp_state.qlike` на 2198 датах; даты (d, t_plus, rv) = `rck.parquet`; Σ вкладов лет = Δ (1e-12); NW-8; B = 10 000; Холм N из `S.T.registered`, m = 7; H-T1, H-T2, наборы А, Б, T-DEC выведены из таблиц; ключ `S.T.eval` до таблиц; выходы до и после равны
CHECK: python3 -W ignore -m models_v2.s18.t_eval --check
EXPECT: «S-T eval --check: ok», код 0; N Холма 868 / 3441, m = 7, H-T1, H-T2, T-DEC
EVIDENCE: «N Холма 868 / 3441, m = 7; H-T1 True (Δ -0.0002 %); H-T2 True (Δ -0.0117 %); T-DEC-2: …; S-T eval --check: ok», код 0 (после `--amend-rename`; sha таблиц сверены с ключом, числа побайтно прежние)

## E.G3 — прежний этап Ж-256 восстановлен
CHECK: python3 -W ignore -m models_v2.s18.t_table --check; git hash-object docs/otchety/harj_struct/S_T_TABLE.csv docs/otchety/harj_struct/S_T_YEARS.csv
EXPECT: «S-T --check: ok»; 3d35d6f4…, 28b3ed03…; файлов S_T_{STATS,GUARD,CONC,SPA,MCS,POWER,PARAMS,SEL,DEC}.csv нет
EVIDENCE: «S-T --check: ok» (код 0); хэши 3d35d6f4efcdb4dd28ed39cb19f4f2da765d46cc, 28b3ed03d072e1805d3d2b7606d5947ffa328d38; `ls S_T_*.csv` — только C0, SLICES, TABLE, TRIMSETS, YEARS

## E.G2 — pytest (закрывает дирижёр)
CHECK: python3 -m pytest tests/test_s18_t_eval*.py -q
EXPECT: все прошли
EVIDENCE: pending — вне владения кодера (тесты пишет тестировщик)

## Реестр
закрыто 3 из 4 (E.G2 — дирижёр); ABANDON: 0; pending: 1
