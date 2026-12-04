# GATES — В12-H5R2: h5, круг 2 — слои уровня по бумаге над GF175 (пол, срез, срез → пол, память всплеска), analitik, 05.12.2026 (записан до счёта, 02:21 MSK по `date`; EVIDENCE — 02:37–02:38)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Обучений бустинга и pytest нет. Диагностика одной командой: `python3 docs/plany/lgbm/gipotezy_h5_r2/diag/r2.py --all`.

## G0 — база воспроизведена первой строкой диагностики
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r2/diag/r2.py --check-base
EXPECT: «М17 dev GF175 0.369363 … |Δ| ≤ 1e-9», «тест 2019 заморожен 0.404545 … |Δ| ≤ 1e-6», «ok», rc 0
EVIDENCE: М17 dev GF175 0.369363 (ref 0.3693627562, |Δ| 0.0e+00); тест 2019 заморожен 0.404545 (|Δ| к T19.csv 7.8e-08): ok — rc 0

## G1 — план и правило (i)–(vii) записаны до первого счёта ступеней и после счёта не менялись
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r2/diag/r2.py --check-order
EXPECT: «время плана < время первого запуска --all; sha256 PORYADOK.md при запуске = текущему: ok», rc 0
EVIDENCE: время плана 2026-12-05 02:19:54 < время первого запуска --all 2026-12-05 02:26:29; sha256 PORYADOK.md при запуске = текущему: ok — rc 0

## G2 — только t⁺ ≤ 31.12.2021: отказ в коде, мутант (строка t⁺ 2022-01-03) ловится
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r2/diag/r2.py --check-guard
EXPECT: «отказ на строке t⁺ > 2021-12-31: ok; max t⁺ dev ≤ 2021-12-31: ok», rc 0
EVIDENCE: отказ на строке t⁺ > 2021-12-31: ok; max t⁺ dev 2021-12-30 ≤ 2021-12-31: ok — rc 0

## G3 — читались только разрешённые файлы (без _add_, full, vorota, ITOG_YEARS, srav, fwd, OTL)
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r2/diag/r2.py --check-reads
EXPECT: «все в списке разрешённых: ok; запрещённых — 0», rc 0
EVIDENCE: чтений 7, все в списке разрешённых: ok; запрещённых — 0 — rc 0

## G4 — PIT без утечки: порча RV после даты X не меняет G строк с d ≤ X (побитно); мутанты «окно якоря +1 день» и «пара закрыта по d вместо t⁺» ловятся
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r2/diag/r2.py --check-leak
EXPECT: «реальный код: max |Δ| = 0 для всех ступеней; мутант якоря: Δ > 0; мутант закрытия: Δ > 0: ok», rc 0
EVIDENCE: первый запуск (порча ×10) — rc 1: мутант закрытия не пойман (Δ 0 у всех ступеней) — проверка была нечувствительна; порча усилена до ×1000 (код ступеней не менялся). Повтор: реальный код Δ 0 у всех 6 рядов; мутант якоря: H5-7 / H5-8 5.82e-04 (у H5-6, H5-9 — 0); мутант закрытия: 4.45e-04 / 2.81e-04 / 3.50e-04 / 8.61e-03 / 8.61e-03; «…: ok» — rc 0

## G5 — вложение: κ = 0, w = 0, α = 0 дают F побитно; строки до 60 закрытых пар = F; срез сохраняет среднее ln F по бумагам даты (≤ 1e-12)
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r2/diag/r2.py --check-nest
EXPECT: «вложение 0; ранние строки 0; рыночная часть ≤ 1e-12: ok», rc 0
EVIDENCE: вложение 0.0e+00; ранние строки (136) 0.0e+00; рыночная часть 3.3e-15 ≤ 1e-12: ok — rc 0

## G6 — таблица ступеней: 5 гипотез, все условия (i)–(vii) и вердикт посчитаны кодом; контролей 11; соседей 5
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r2/diag/r2.py --check-tables
EXPECT: «STUPENI: гипотез 5 (+1 справочно), у каждой (i)…(vii) и вердикт; KONTROLI 11; SOSEDI 5; MTLR_DEK2019 есть: ok», rc 0
EVIDENCE: STUPENI: гипотез 5 (+1 справочно), у каждой (i)…(vii) и вердикт; KONTROLI 11; SOSEDI 5; MTLR_DEK2019 есть: ok — rc 0

## G7 — замороженный протокол теста 2019: параметры слоя на всех строках 2019 года равны значению на 2018-12-31, в оценку входят только пары t⁺ ≤ 2018-12-31
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r2/diag/r2.py --check-frozen
EXPECT: «параметры 2019 постоянны и равны значению на 2018-12-31; закрытых пар у строк 2019 = на 2018-12-31: ok», rc 0
EVIDENCE: параметры 2019 постоянны и равны значению на 2018-12-31; закрытых пар у строк 2019 = на 2018-12-31: ok — rc 0

## G8 — карточки H5-6…H5-9 (поля как H22-16) с числами из diag/STUPENI.csv
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r2/diag/r2.py --check-cards
EXPECT: «карточек 4; у каждой 9 разделов: ok; числа эффекта найдены в STUPENI.csv: ok», rc 0
EVIDENCE: карточек 4; у каждой 9 разделов: ok; числа эффекта найдены в STUPENI.csv: ok — rc 0

## ABANDON
(нет)

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
