# GATES — лист В20-MON (H22-70, «только MON»), kodir, 05.12.2026

Команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; R = `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. Записан до регистрации карточки и до первого счёта пакета. EVIDENCE записаны по выполненным командам 05.12.2026 (15:26–15:32 МСК).

## G1 — карточка и PORYADOK зарегистрированы до первого счёта пакета
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22mo --check-cards
EXPECT: cards: OK (sha = REGISTR.md; ни один ряд / таблица листа не старше регистрации)
EVIDENCE: cards: OK (15:26 до первого счёта и 15:32 после всех таблиц); регистрация 15:21:59, первый счёт на настоящих рядах — `--base` 15:26

## G2 — известные ответы: ENS.K 0,434424 и BAG 0,459742 (допуск 5e-7), плюс диагностика 0,426707 / 0,521731 / 0,407841
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22mo --data-root R --base
EXPECT: base: OK
EVIDENCE: base: ENS.K 0.434424 OK; BAG 0.459742 OK; MON.only 0.426707 OK; F3.only 0.521731 OK; MON.full 0.407841 OK; слои к конвейеру max |Δ ln F| ENS 0.0, K1 0.0; base: OK

## G3 — тесты синтетики и мутантов (усреднение по B — известный ответ; вес F3 = 0 = ряд MON; мутант «в ряд попал F3» ловится; отказ на t⁺ > 2021-12-31)
CHECK: python3 -m pytest -q tests/test_gl3v_lgbm_h22mo.py
EXPECT: все passed, 0 failed
EVIDENCE: 11 passed (15:32). Мутанты кода в памяти (скрипт сессии): 12 из 12 пойманы — вес F3 0→½, арифметическое среднее, check_cut выключен, мета члена не проверяется, дата мета не проверяется, год 2022 разрешён, ddof = 0, «лучше медианы» нестрого, порог без запаса, приём без «плюс без 2020», половины ≤ 5 %, доля 2020 по всем строкам

## G4 — таблицы листа посчитаны и записаны; сверка с записанным
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22mo --data-root R --table; затем --check
EXPECT: write …; check: OK
EVIDENCE: write: MON_A_odinochnye.csv MON_A2_svodka.csv MON_B_sravnenie.csv MON_VERDICT.csv MON_TICKERS.csv MON_META.csv READ_FILES.csv; check: OK (15:31:51)

## G5 — вес F3 = 0 под слоями равен ряду «только MON» (max |Δ ln F| = 0) и параметры слоёв оцениваются заново
CHECK: входит в --check (строки «weight0» и «pit»)
EXPECT: weight0: max |Δ ln F| = 0.0; pit: 0.0 до 2020 при изменении ряда с 2020 года и > 0 после
EVIDENCE: weight0: 0.0 (вес 1: 0.0); pit: 0.0 до 2020, 0.4561 на строках с 2020 года

## G6 — запреты: ряды читались только dev (max t⁺ и дата теста ≤ 2021-12-31 в мета), только файлы `h22bag` листа В17-BAG, ничего с full / gate / vorota
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22mo --data-root R --check  (печатает max_tp_fit, max_date_test, число прочитанных файлов; `READ_FILES.csv`)
EXPECT: max ≤ 2021-12-31; 480 пар npy + json (MON 240, F3 240); имён с full / gate / vorota 0
EVIDENCE: bounds: max t⁺ обучения 2019-12-30, max дата теста (мета) 2021-11-30, max t⁺ кадра 2021-12-30, max дата кадра 2021-11-30; пар 480 (MON 240, F3 240), запрещённых имён 0; `--gate` → отказ rc 2

## G7 — существующие пакеты ворот и слоёв не тронуты
CHECK: git status --short models_v2/gl3v/lgbm_h22bag models_v2/gl3v/lgbm_h22bagf models_v2/gl3v/lgbm_h22m tests/test_gl3v_lgbm_vorota_sha.py docs/plany/lgbm/VOROTA.csv; git status --short (только свои пути)
EXPECT: первая команда — пусто; во второй новые пути листа — только `models_v2/gl3v/lgbm_h22mo/`, `tests/test_gl3v_lgbm_h22mo.py`, `docs/plany/lgbm/gipotezy_h22_r13/`, `data/regen/gl3v_lgbm/h22mo/`
EVIDENCE: первая команда — пусто (15:32); во второй свои пути: `models_v2/gl3v/lgbm_h22mo/`, `tests/test_gl3v_lgbm_h22mo.py`, `docs/plany/lgbm/gipotezy_h22_r13/` (data/regen/gl3v_lgbm/h22mo/ вне git); прочие `??` (UPR8, h22ic, h5l, gipotezy_h22_r14, h5_r11, их тесты) — чужие листы

## G8 — отчёт ≤ 500 слов в ответе, полный — `OTCHET_V20_MON.md`; все числа из таблиц листа
CHECK: ls docs/plany/lgbm/gipotezy_h22_r13/OTCHET_V20_MON.md; числа отчёта сверены с `MON_*.csv`
EXPECT: файл есть; расхождений нет
EVIDENCE: файл есть; числа (ранги, z, доли 2020, бумаги, p DM, половины, деревья) сверены с MON_A2_svodka.csv / MON_B_sravnenie.csv / MON_VERDICT.csv / MON_TICKERS.csv / MON_META.csv

## ABANDON
(нет)

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
