# GATES — лист В17-BAG (H22-60), kodir, 05.12.2026

Команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; R = `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. Записан 12:34–12:36 до регистрации карточки (12:35:55) и до первого обучения кандидата (12:38:08).

## G1 — карточка и PORYADOK зарегистрированы до первого обучения кандидата
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22bag --check-cards
EXPECT: cards: OK (sha = REGISTR.md; ни один ряд кандидата в data/regen/gl3v_lgbm/h22bag/ не старше регистрации)
EVIDENCE: cards: OK (до обучений 12:37, после 480 обучений 12:55); регистрация 12:35:55, запуск обучений 12:38:08

## G2 — известный ответ: ENS.K М17 dev 0,434424 (и ENSK1.K 0,417082)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22bag --data-root R --base
EXPECT: base: OK, М17 ENS.K = 0,434424 (допуск 5e-7)
EVIDENCE: base: М17 ENS.K = 0.434424, ENSK1.K = 0.417082; max |Δ ln F| слоёв листа к конвейеру: ENS 0.0, K1 0.0; base: OK

## G3 — известный ответ обучения: F3 и MON шаг 2017 зерно 42 побитно
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22bag --data-root R --known
EXPECT: known: DONE (побитно оба члена)
EVIDENCE: F3 s42 шаг 2017: 4284 строк, 1471 дерево, max |Δ ln F| = 0.0, побитно True; MON — так же; known: DONE

## G4 — 480 обучений готово
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22bag --data-root R --status
EXPECT: models_done 480 / 480
EVIDENCE: F3 240/240, MON 240/240, stale_files 0 (12:55:36)

## G5 — таблицы (а)–(г), П10 и строка BAGK1 посчитаны и записаны
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22bag --data-root R --table; затем --check
EXPECT: write …; check: OK
EVIDENCE: write: BAG_A_odinochnye.csv BAG_B_sravnenie.csv BAG_VERDICT.csv BAG_TICKERS.csv BAG_META.csv; check: OK

## G6 — тесты синтетики и мутантов (мутант-утечка ловится — условие (4) П10)
CHECK: python3 -m pytest -q tests/test_gl3v_lgbm_h22bag.py
EXPECT: все passed, 0 failed
EVIDENCE: 13 passed; подмена кода (проверка PIT выключена; строки вместо дат; зерно b + seed; арифметическое среднее; П10 без модуля) — каждый мутант ловится тестом (скрипт в сессии: «мутант 1…5 пойман»)

## G7 — существующие пакеты ворот не тронуты
CHECK: python3 -m pytest -q tests/test_gl3v_lgbm_vorota_sha.py; git status --short (только свои пути)
EXPECT: passed; в статусе только models_v2/gl3v/lgbm_h22bag/, tests/test_gl3v_lgbm_h22bag.py, docs/plany/lgbm/gipotezy_h22_r10/, data/regen/gl3v_lgbm/h22bag/
EVIDENCE: 29 passed (13 + 16 vorota_sha); новых путей, кроме своих, в статусе нет (прочие `??` — чужие сессии: data/regen/gl3v/UPR8, gipotezy_h5_r8, proverka/PRIZN)

## G8 — запреты: нет чтения окна после 2021 (max t⁺ обучения и теста ≤ 2021-12-31 в мета рядов)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22bag --data-root R --status (max_tp_fit, max_date_test)
EXPECT: max t⁺ ≤ 2021-12-31
EVIDENCE: max_tp_fit 2019-12-30, max_date_test 2021-11-30 (оба члена); в коде отказ `define.check_use` и фильтр чтения панели `lgbm_h22n.panel` (≤ 2021-12-31)

## G9 — отчёт OTCHET_V17_BAG.md с числами из таблиц
CHECK: РУЧНОЙ — числа отчёта сверяются с таблицами `BAG_*.csv` (--table); сверка глазами
EXPECT: каждое число отчёта — из таблицы или команды
EVIDENCE: числа взяты из BAG_A / BAG_B / BAG_VERDICT / BAG_TICKERS / BAG_META (13:00)

## ABANDON
нет

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0 (G9 — ручной гейт)
