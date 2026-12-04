# GATES — В11-H5R1: h5 тест 2019, разбор хвоста 85 строк и гипотезы H5-…, analitik, 05.12.2026 (записан до счёта, 01:56 MSK по `date`; EVIDENCE — 02:13)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Обучений бустинга и pytest нет.

## G0 — база воспроизведена первой строкой диагностики
CHECK: python3 docs/plany/lgbm/gipotezy_h5/diag/h5r1.py --check-base
EXPECT: «М17 dev GF175 0.369363 (ref 0.3693627562, |Δ| ≤ 1e-9)», «тест 2019 заморожен 0.404545 (|Δ| ≤ 1e-6 к T19.csv)», «вклад хвоста 0.0592», rc 0
EVIDENCE: М17 dev GF175 0.369363 (ref 0.3693627562, |Δ| 0.0e+00); тест 2019 заморожен 0.404545 (|Δ| к T19.csv 7.8e-08); вклад хвоста 0.0592: ok — rc 0

## G1 — карточек гипотез ≥ 3 (поля как H22-16)
CHECK: python3 docs/plany/lgbm/gipotezy_h5/diag/h5r1.py --check-cards
EXPECT: «карточек N ≥ 3; у каждой 9 разделов: ok», rc 0
EVIDENCE: карточек 5 ≥ 3; у каждой 9 разделов: ok; … — rc 0

## G2 — диагностика одной командой; только t⁺ ≤ 31.12.2021 (отказ в коде), мутант отказа ловится
CHECK: python3 docs/plany/lgbm/gipotezy_h5/diag/h5r1.py --all && python3 docs/plany/lgbm/gipotezy_h5/diag/h5r1.py --check-guard
EXPECT: rc 0; таблицы diag/*.csv записаны; «отказ на строке t⁺ > 2021-12-31: ok; max t⁺ dev ≤ 2021-12-31: ok»
EVIDENCE: --all rc 0 (02:08–02:09, 14 таблиц diag/*.csv); отказ на строке t⁺ > 2021-12-31: ok; max t⁺ dev 2021-12-30 ≤ 2021-12-31: ok — rc 0

## G3 — чисел full нет: читались только разрешённые файлы
CHECK: python3 docs/plany/lgbm/gipotezy_h5/diag/h5r1.py --check-reads
EXPECT: «чтений K, все в списке разрешённых; _add_, full, vorota, ITOG_YEARS, srav — 0», rc 0
EVIDENCE: чтений 9, все в списке разрешённых: ok; _add_, full, vorota, ITOG_YEARS, srav — 0 — rc 0 (оговорка: числа full версий видны в назначенном к чтению `itog/ITOG.md`, разд. 1–3, и в шапке `zadaniya/V11.md` — в расчёт не входят, см. отчёт)

## G4 — ожидание каждой карточки — число диагностики (есть в diag/*.csv)
CHECK: python3 docs/plany/lgbm/gipotezy_h5/diag/h5r1.py --check-cards
EXPECT: «числа ожидания карточек найдены в diag/H5_GIPOTEZY.csv: ok», rc 0
EVIDENCE: числа ожидания карточек найдены в diag/H5_GIPOTEZY.csv: ok — rc 0

## G5 — таблица стыков лет dev (4 стыка: январь 2018, 2019, 2020, 2021) и тип даты цели
CHECK: python3 docs/plany/lgbm/gipotezy_h5/diag/h5r1.py --check-tables
EXPECT: «STYKI: 4 стыка dev + тест 2019; TIPY: категорий ≥ 6, по годам 2017–2021: ok», rc 0
EVIDENCE: STYKI: 4 стыка dev + тест 2019 1; TIPY: категорий 14, по годам 2017–2021: ok — rc 0

## ABANDON
(нет)

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0
