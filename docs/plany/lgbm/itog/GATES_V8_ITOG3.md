# GATES — В8-ITOG3, kodir, 04.12.2026

Файл гейтов написан после правки, а не до неё (отступление от polnota.md п. 1); EVIDENCE — фактические выводы команд. R = /Users/nilysenok/Developer/PhD_Vol_trading_gl3v. Копии прежних csv до правки — scratch `itog_do3/`.

## G1 — --check rc 0 после --write
CHECK: python3 -m models_v2.gl3v.lgbm_itog --write --data-root R; python3 -m models_v2.gl3v.lgbm_itog --check --data-root R
EXPECT: rc 0, «ВСЕ ТАБЛИЦЫ РАВНЫ ЗАПИСАННЫМ», последняя дата < 2026-03-02
EVIDENCE: «последняя дата в расчёте: 2025-12-30 (< 2026-03-02: True)», «ВСЕ ТАБЛИЦЫ РАВНЫ ЗАПИСАННЫМ; сверка ok», rc=0

## G2 — pytest зелёный
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog*.py -q
EXPECT: passed, 0 failed, 0 skipped
EVIDENCE: 36 passed (прежние 32 + 4 новых; тест сложности не пропущен)

## G3 — сверка М17 full и dev новых версий с VOROTA_REZULTAT.csv (1e-9)
CHECK: строки ITOG_SVERKA.csv для H22-11.ENS и H22-18.ENSK1
EXPECT: все ok; sha ряда = ворота; строки 39488, даты 2325
EVIDENCE: 14 строк ok (по 7), FAIL 0; Δ М17 full 0.0 при 9 знаках csv; sha256 файлов 87ab4c08… и e6f543e4… = ITOG_FILES.csv ok

## G4 — прежние строки побитно те же
CHECK: diff scratch itog_do3/*.csv против docs/plany/lgbm/itog/*.csv, строки «<»
EXPECT: 0 удалённых/изменённых
EVIDENCE: 8 файлов, removed/changed total = 0; добавлено: VERSII 2, SLOZHNOST 2, SUMMARY 2, 2019 2, FILES 2, SLOZHNOST_ITOG 2, YEARS 18, SVERKA 14

## G5 — раздел «Итоговые версии сессии 04.12» в ITOG.md: 6 строк
CHECK: pytest -k final_table
EXPECT: passed
EVIDENCE: passed (VOL, GF175, ENSK1, ENS, S3, F3; статусы и номера открытий)

## G6 — сложность ENS / ENSK1: деревья и листья = F3 + MON по журналам
CHECK: pytest -k ens_complexity
EXPECT: passed (не skipped)
EVIDENCE: passed; MON 27 моделей: деревья 633,1, листья 54 311,7; сумма с F3: 1392,3 / 95 571,5

## G7 — файлы данных не выходят за 2026-03-02
CHECK: последняя дата в расчёте; чтение журналов MON — только шаги с годом ≤ 2025
EXPECT: max_date < 2026-03-02; тест mon_trees отсекает 2026
EVIDENCE: 2025-12-30; test_mon_trees_known_answer_and_year_cut passed
