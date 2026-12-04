# GATES — В12-H5R3: h5, круг 3 — ансамбль GF175 с другими сохранёнными рядами LightGBM h5, analitik, 05.12.2026 (записан до счёта, 02:23 MSK по `date`; EVIDENCE — 02:41)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Обучений бустинга и pytest нет. Диагностика: `python3 docs/plany/lgbm/gipotezy_h5_r3/diag/h5r3.py --all`.

## G0 — база воспроизведена первой строкой диагностики
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r3/diag/h5r3.py --check-base
EXPECT: «М17 dev GF175 0.369363 (|Δ| ≤ 1e-9 к 0.3693627562)», «тест 2019 заморожен 0.404545 (|Δ| ≤ 1e-6)», «тот же тест из dev-рядов: |Δ| ≤ 1e-9», rc 0
EVIDENCE: М17 dev GF175 0.369363 (|Δ| 0.0e+00); тест 2019 заморожен 0.404545 (|Δ| 7.8e-08); тот же тест из dev-рядов: |Δ| 0.0e+00; max |Δ ln f| t19 к dev 0.0e+00: ok — rc 0

## G1 — перечень кандидатов и правило (i)–(vii) записаны до первого счёта ансамблей; счёт не вышел за перечень
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r3/diag/h5r3.py --check-order
EXPECT: «время PORYADOK.md < время первого счёта ансамблей: ok; кандидатов в счёте = в перечне: ok», rc 0
EVIDENCE: время PORYADOK.md 2026-12-05 02:23:45 < время первого счёта ансамблей 2026-12-05 02:31:54: ok; кандидатов в счёте 26 = в перечне 26: ok — rc 0

## G2 — только строки t⁺ ≤ 31.12.2021 (отказ в коде), мутант отказа ловится
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r3/diag/h5r3.py --check-guard
EXPECT: «отказ на строке t⁺ > 2021-12-31: ok; max t⁺ всех рядов ≤ 2021-12-31: ok», rc 0
EVIDENCE: отказ на строке t⁺ > 2021-12-31: ok; max t⁺ всех рядов (75 кадров) 2021-12-30 ≤ 2021-12-31: ok — rc 0

## G3 — читались только разрешённые файлы
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r3/diag/h5r3.py --check-reads
EXPECT: «чтений K, все в списке разрешённых: ok; запрещённых 0», rc 0
EVIDENCE: чтений 105, все в списке разрешённых: ok; запрещённых 0 — rc 0

## G4 — таблица кандидатов и таблица ансамблей по всему перечню
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r3/diag/h5r3.py --check-tables
EXPECT: «KANDIDATY: все из перечня; ENSAMBLI: все из перечня, 7 критериев и вердикт у каждого; PIT-выбор и оракул есть: ok», rc 0
EVIDENCE: KANDIDATY: все из перечня (26): ok; ENSAMBLI: все из перечня, 7 критериев и вердикт у каждого: ok; PIT-выбор и оракул есть: ok — rc 0

## G5 — тест 2019 в замороженном протоколе: статусы по паспорту шага 2019
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r3/diag/h5r3.py --check-t19
EXPECT: «у каждого кандидата: статус шага 2019 из паспорта; принятые — тест заморожен посчитан; прочие — помечены: ok», rc 0
EVIDENCE: у каждого кандидата (26): статус шага 2019 из паспорта; принятые — тест заморожен посчитан; прочие — помечены: ok — rc 0 (принятых 0; 24 — справочно «не гипотеза»; 2 — «нужен отдельный прогон»)

## G6 — карточки H5-10…
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r3/diag/h5r3.py --check-cards
EXPECT: «карточек N ≥ 3; у каждой 9 разделов: ok; числа найдены в diag/ENSAMBLI.csv: ok», rc 0
EVIDENCE: карточек 5 ≥ 3; у каждой 9 разделов: ok; числа найдены в diag/ENSAMBLI.csv: ok — rc 0

## ABANDON (только с причиной; гейт не удалять и не переписывать)
(нет)

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
