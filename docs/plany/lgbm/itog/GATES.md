# GATES — В1-ITOG, kodir, 04.12.2026

## G1 — --check: таблицы пересобраны и равны записанным; ничего не пишет
CHECK: LGBM_ITOG_DATA_ROOT=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v python3 -m models_v2.gl3v.lgbm_itog --check; хэш (shasum) файлов docs/plany/lgbm/itog до и после
EXPECT: rc 0, хэши равны
EVIDENCE: «ВСЕ ТАБЛИЦЫ РАВНЫ ЗАПИСАННЫМ; сверка ok», rc=0, HASH_EQUAL (04.12)

## G2 — М17 full каждой версии = FIX (≤ 1e-6, где в манифесте ≥ 6 знаков; иначе в пределах округления) и TSELI_12 (округление 4 знаков); S0 = C3_FULL 0,8444
CHECK: ITOG_SVERKA.csv: строки со статусом не ok
EXPECT: красных (FAIL) нет
EVIDENCE: 43 строки ok; 1 строка «РАСХОЖДЕНИЕ печати» (S0 печатный h5: печать 0,821 / пересчёт D1 1,629 = 0,504) — не FAIL, раскрыто; M17 full: R2 0,635722571 = FIX 0,635722571 (Δ 0), GF175 Δ 0, F3 Δ 0, T400 Δ 0; F2f 0,373668463 против FIX/TSELI 0,3737 (округление 4 знаков, Δ 3,2e-5); S0 h22 М17 0,844387 против C3_FULL 0,8444

## G3 — известный ответ на синтетике (3 года, 17 бумаг, разная длина, ручной расчёт на дробях): свёртки различны и равны; мутанты пойманы
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog.py -q
EXPECT: passed
EVIDENCE: 21 passed (в т.ч. 5 мутантов свёрток, мутант «год по t⁺», мутант чтения без фильтра дат)

## G4 — все тесты листа зелёные
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog*.py -q
EXPECT: passed, 0 failed
EVIDENCE: 21 passed in 0.51s

## G5 — неизвестный флаг/нет флага: отказ без записи
CHECK: python3 -m models_v2.gl3v.lgbm_itog --help-me; хэши до и после
EXPECT: rc 2, файлы не изменены
EVIDENCE: «ОТКАЗ: … ничего не записано», rc=2, HASH_EQUAL_AFTER_BAD_FLAG; тест test_cli_unknown_flag_refuses_without_write (build не вызывается)

## G6 — в расчёте нет строк с датой >= 2026-03-02
CHECK: --check печатает последнюю дату; ITOG_SUMMARY.csv max_date; печатные ряды читаются с фильтром чтения date < 2026-03-02
EXPECT: последняя дата < 2026-03-02
EVIDENCE: «последняя дата в расчёте: 2025-12-30 (< 2026-03-02: True)»; тест test_printed_reader_never_loads_rows_from_2026_03_02

## G7 — 0,870 / 0,928 на h22: ряд и свёртка названы расчётом
CHECK: ITOG.md раздел 7 (render.claim, числа из расчёта)
EXPECT: ряды названы, числа не вписаны
EVIDENCE: 0,870 = S0 печатный «по годам» (а) 0,8700 / (б) 0,8702; 0,928 = F3, М17 0,9280; S0 по бумагам (М17) 0,8444 — «та же модель» не подтверждается

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
