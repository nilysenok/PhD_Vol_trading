# GATES — лист В22-CHLEN (H22-93 / 94 / 95, третий член на устойчивой базе BAG), kodir, 05.12.2026

Команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; R = `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. Записан до регистрации карточек и до первого счёта кандидата (регистрация 17:10:00). EVIDENCE записаны по выполненным командам 05.12.2026 (17:12–17:16 МСК).

## G1 — карточки и PORYADOK зарегистрированы до первого счёта кандидата
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22e --check-cards
EXPECT: cards: OK (sha = REGISTR.md; ни одна таблица / ряд листа не старше регистрации)
EVIDENCE: cards: OK (17:12:57 до первого счёта и 17:16 после всех таблиц); регистрация 17:10:00, первый счёт на настоящих рядах — `--base` 17:12:57–17:13:06

## G2 — известные ответы: ENS.K 0,434424; BAG 0,459742; BAG b = 1…8 0,459145; «только MON» 0,426707 (допуск 5e-7)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22e --data-root R --base
EXPECT: base: OK
EVIDENCE: base: ENS.K 0.434424 OK; BAG 0.459742 OK; BAG.b1-8 0.459145 OK; MON.only 0.426707 OK; слои к конвейеру max |Δ ln F| ENS 0.0, K1 0.0; base: OK

## G3 — покрытие: ряд каждого кандидата на кадре dev полностью (кадр без ряда 0, ряд вне кадра 0, дубли 0, нечисловых 0); расхождение — раскрыто числом
CHECK: вывод --base (строки cover) и COVERAGE.csv
EXPECT: cover: по трём кандидатам и трём зёрнам кадр без ряда = 0 либо отказ с числами
EVIDENCE: 9 строк cover (3 кандидата × 3 зерна): строк ряда 21097 / кадра 21097; кадр без ряда 0, ряд вне кадра 0, дубли 0, нечисловых 0, расхождение RV 0.0; max дата 2021-11-30

## G4 — тесты на синтетике: среднее трёх — известный ответ; сдвиг контроля; мутант «кандидат выровнен по t⁺ вместо d» ловится; отказ на t⁺ > 2021-12-31; мутанты правил
CHECK: python3 -m pytest -q tests/test_gl3v_lgbm_h22e.py
EXPECT: все passed, 0 failed
EVIDENCE: 15 passed (17:16). Мутанты кода в памяти (скрипт сессии): 13 из 13 пойманы — среднее трёх арифметическое, копия MON с весом F3 ⅔, сдвиг 0, общий сдвиг по кадру, check_cut выключен, копия MON нестрого, контроль ≤ ½, приём без «плюс без 2020», (д) «н/п» засчитан, (е) одна читка (BAG8 / 0,0315), --gate разрешён, разброс min − max

## G5 — проход 1: таблицы посчитаны и записаны; сверка с записанным
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22e --data-root R --table; затем --check
EXPECT: write …; check: OK
EVIDENCE: write: SHEET.csv VERDICT.csv TICKERS.csv COVERAGE.csv CAND_FILES.csv READ_FILES.csv (17:13:23); check: OK (17:13:32 и 17:14:43)

## G6 — контроль: сдвиг 252 даёт контрольный ряд с тем же распределением (сортированные значения равны) и меняет результат; PIT слоёв: изменение ряда с 2020 года не меняет строки до 2020
CHECK: входит в --check (строки shift, pit)
EXPECT: shift: max |sort(x) − sort(x₂₅₂)| = 0, ряд изменён; pit: 0.0 до 2020, > 0 после
EVIDENCE: shift: 0.0, ряд изменён: True; pit: 0.0 до 2020, 0.4669 на строках с 2020 года

## G7 — запреты: читались только dev (max дата и t⁺ ≤ 2021-12-31), только 15 файлов на кандидата и 480 файлов BAG, имён с full / gate / vorota / _add_ / fwd / OTL нет; `--gate` → отказ
CHECK: вывод --check (строки bounds); python3 -W ignore -m models_v2.gl3v.lgbm_h22e --gate; echo rc
EXPECT: bounds ≤ 2021-12-31, запрещённых имён 0; rc 2
EVIDENCE: bounds: max t⁺ обучения 2019-12-30, max дата теста (мета) 2021-11-30, max t⁺ кадра 2021-12-30, max дата кадра 2021-11-30, max дата рядов кандидатов 2021-11-30; файлов BAG 480, запрещённых имён 0; `--gate` → «отказ…», rc=2

## G8 — проход 2: сделан для прошедших проход 1; если прошедших нет — не делается и сказано в отчёте
CHECK: VERDICT.csv (строки «ИТОГ: прошёл»)
EXPECT: проход 2 — только для «прошёл = да»
EVIDENCE: «ИТОГ: прошёл» = нет у H22-93, H22-94, H22-95 → проход 2 не делался (обучений 0), сказано в OTCHET_V22_CHLEN.md

## G9 — существующие пакеты ворот и слоёв не тронуты; пишется только в свои пути
CHECK: git status --short models_v2/gl3v/lgbm_h22bag models_v2/gl3v/lgbm_h22bagf models_v2/gl3v/lgbm_h22m models_v2/gl3v/lgbm_h22mo models_v2/gl3v/lgbm_h22t models_v2/gl3v/lgbm_h22h models_v2/gl3v/lgbm_s0 tests/test_gl3v_lgbm_vorota_sha.py docs/plany/lgbm/VOROTA.csv
EXPECT: пусто
EVIDENCE: пусто (17:16); новые пути листа: models_v2/gl3v/lgbm_h22e/, tests/test_gl3v_lgbm_h22e.py, docs/plany/lgbm/gipotezy_h22_r16/ (data/regen/gl3v_lgbm/h22e/ вне git)

## G10 — отчёт ≤ 500 слов в ответе, полный — `OTCHET_V22_CHLEN.md`; все числа из таблиц листа
CHECK: файл существует; числа сверены с SHEET.csv / VERDICT.csv
EXPECT: файл существует; числа совпадают
EVIDENCE: OTCHET_V22_CHLEN.md записан (числа — из вывода --table и SHEET.csv / VERDICT.csv); ответ дирижёру — отдельно, ≤ 500 слов

## ABANDON
нет

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0
