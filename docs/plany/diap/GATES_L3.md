# GATES — L3 позиции S5/S6 и команда пересчёта, kodir, 04.12.2026

## G1 — сверка с сохранёнными позициями по S5/S6 A,B,C,D, 17 бумаг, 2022–2026
CHECK: python3 scripts/diap/pereschet.py --prognozy moex_volatility/results/final/strategies/data/vpred_aligned.parquet --vyhod docs/plany/diap/vyhod/ishodnye --sverka
EXPECT: OK либо перечень несовпадений с причинами (до строки кода/файла)
EVIDENCE: код 0; «позиции: 164092 строк; время 436 с», итог `OK`; l3_sverka.csv 646 ключей, мин. доля совпавших 1.0 (S5/S6 × A,B,C,D; 2022–2025 по 68 ключей, 2026 по 17 для A,B,D; C 2026 в эталоне нет). Журнал docs/plany/diap/tables/l3_progon.log. Закрыт.

## G2 — повторный запуск даёт побайтно те же позиции
CHECK: shasum -a 256 vyhod/ishodnye/pozicii_S5S6_daily.parquet vyhod/povtor/pozicii_S5S6_daily.parquet
EXPECT: хэши равны
EVIDENCE: 09622b8d95a6280a3ec79a66… = 09622b8d95a6280a3ec79a66… (также parametry.csv, gorizont.csv равны; три полных прогона). Закрыт.

## G3 — тесты l3
CHECK: python3 -m pytest tests/diap -q -k l3
EXPECT: passed
EVIDENCE: «24 passed, 13 deselected in 186.56s» (с интеграцией, до правок обработки нечитаемого файла); после них «23 passed, 14 deselected in 0.91s» (-k "l3 and not integr"). Закрыт.

## G4 — мутации (сдвиг прогноза, исполнение не по close, pivot по текущей неделе, подмена прогнозов при том же манифесте) роняют тесты, в отдельной копии
CHECK: python3 scripts/diap/l3_mutacii.py (мутирует копию во временном каталоге)
EXPECT: все мутации пойманы (тест падает)
EVIDENCE: исходная копия «22 passed»; M1, M2a, M2b, M2c, M3a, M3b, M4, M5, M6, M7 — все «ПОЙМАНА»; «ИТОГ: все мутации пойманы». Закрыт.

## G5 — в git status только владение
CHECK: git status --short
EXPECT: только файлы из раздела «Владение»
EVIDENCE: новые файлы L3: GATES_L3.md, L3_OTCHET.md, tables/l3_*, vyhod/, scripts/diap/{pereschet,l3_*}.py, scripts/diap/legacy_c22a4b3/, tests/diap/test_l3_*.py; остальное в status — чужие (L1, L2, ранее проиндексированное). tests/diap/conftest.py не создан: хук отказал (см. отчёт, отступление 1). Закрыт.

## G6 — позиция дня t не меняется при подмене прогнозов дат > t (тест)
CHECK: python3 -m pytest tests/diap -q -k l3_bezzagljad
EXPECT: passed
EVIDENCE: входит в прогон G3 (5 тестов: 4 юнит + интеграция на SBER); passed. Закрыт.

## G7 — B: установлено отличие wf_positions_B от B в daily_positions_pre2026 и генератор
CHECK: L3_OTCHET.md, раздел wf_positions_B.parquet
EXPECT: названо число расхождений и генератор либо «не найден» с перечнем проверенного
EVIDENCE: доли совпадения по стратегиям названы (S5 98,51 %, S6 96,52 %, S3 48,6 % и т. д.); вероятный генератор stage3b_reoptimize_b.py, не подтверждён пересчётом — так и записано. Закрыт с оговоркой (генератор не доказан).

## G8 — горизонты B,C,D сверены с v4_horizon_selections.csv
CHECK: docs/plany/diap/tables/l3_gorizont.csv
EXPECT: доля совпадения по (бумага, год)
EVIDENCE: B 136/136, C 136/136 (76 — запасной вариант C=A без горизонта), D 136/136; годы 2022–2025. Закрыт.

## Реестр
закрыто 8 из 8 (G7 с оговоркой); ABANDON: 0; pending: 0
