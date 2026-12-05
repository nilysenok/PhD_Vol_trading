# GATES — В13-H5R4: h5, круг 4 — общий уровень даты над `H5-7.SREZ`, analitik, 05.12.2026 (записан до счёта, 02:50 MSK по `date`; EVIDENCE — 02:58–03:01)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Обучений бустинга и pytest нет. Диагноз: `python3 docs/plany/lgbm/gipotezy_h5_r4/diag/r4.py --diag`; ступени: `python3 docs/plany/lgbm/gipotezy_h5_r4/diag/r4.py --all`.

## G0 — базы воспроизведены первой строкой: М17 dev GF175 0,369363; М17 dev H5-7 0,361472 (+2,14 %); тест 2019 заморожен GF175 0,404545 и H5-7 0,386889
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r4/diag/r4.py --check-base
EXPECT: «… ok», rc 0 (|Δ| GF175 dev ≤ 1e-9, тест ≤ 1e-6; H5-7 dev и тест ≤ 5e-7 к числам STUPENI.csv круга 2)
EVIDENCE: М17 dev GF175 0.369363 (ref 0.3693627562); М17 dev H5-7 0.361472 (ref 0.361472, +2.14 %); тест 2019 заморожен GF175 0.404545 (ref 0.404545), H5-7 0.386889 (ref 0.386889): ok — rc 0

## G1 — диагноз п. 1 посчитан до плана; план и правило (i)–(vii) записаны в PORYADOK.md до первого счёта ступеней и после него не менялись
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r4/diag/r4.py --check-order
EXPECT: «время диагноза < время плана < время первого запуска --all; sha256 PORYADOK.md при запуске = текущему: ok», rc 0
EVIDENCE: время диагноза 2026-12-05 02:54:17 < время плана 2026-12-05 02:55:25 < время первого запуска --all 2026-12-05 02:57:12; sha256 PORYADOK.md при запуске = текущему: ok — rc 0

## G2 — только t⁺ ≤ 31.12.2021: отказ в коде, мутант (строка t⁺ 2022-01-03) ловится
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r4/diag/r4.py --check-guard
EXPECT: «отказ на строке t⁺ > 2021-12-31: ok; max t⁺ dev ≤ 2021-12-31: ok», rc 0
EVIDENCE: отказ на строке t⁺ > 2021-12-31: ok; max t⁺ dev 2021-12-30 ≤ 2021-12-31: ok — rc 0

## G3 — читались только разрешённые файлы (без _add_, full, vorota, ITOG_YEARS, srav, proverka, fwd, OTL)
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r4/diag/r4.py --check-reads
EXPECT: «все в списке разрешённых: ok; запрещённых — 0», rc 0
EVIDENCE: чтений 7, все в списке разрешённых: ok; запрещённых — 0 — rc 0

## G4 — PIT без утечки: порча RV после X ×1000 не меняет G строк d ≤ X (побитно) у всех ступеней; мутанты «окно уровня рынка +1 день» и «пара закрыта по d» ловятся
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r4/diag/r4.py --check-leak
EXPECT: «реальный код: max |Δ| = 0 для всех ступеней; мутант окна: Δ > 0; мутант закрытия: Δ > 0: ok», rc 0
EVIDENCE: реальный код Δ 0 у H5-15 / H5-16 / H5-17; мутант окна: 5.84e-06 / 0 / 0; мутант закрытия: 1.73e-05 / 0 / 0; «…: ok» — rc 0. Оговорка: у H5-16 и H5-17 мутанты в окне проверки не видны (PIT держит ступени выключенными с 2018 по середину 2019); функции уровня D и закрытых пар у трёх ступеней общие, чувствительность показана на H5-15.

## G5 — вложение и ортогональность срезу: параметр «выкл» даёт вход побитно; ранние строки (< 60 пар) без изменений; относительная часть даты (ln G − среднее по дате) не меняется (≤ 1e-12)
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r4/diag/r4.py --check-nest
EXPECT: «вложение 0; ранние строки 0; относительная часть ≤ 1e-12: ok», rc 0
EVIDENCE: вложение 0.0e+00; ранние строки (136) 0.0e+00; относительная часть 7.1e-15 ≤ 1e-12: ok — rc 0

## G6 — таблицы: диагноз (наклоны по годам, окна 66 / 252, вне 2020-02…04); ступени ≥ 3 гипотез со всеми (i)–(vii) и вердиктом; контроли; соседи
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r4/diag/r4.py --check-tables
EXPECT: «DIAG ok; STUPENI: гипотез N ≥ 3, у каждой (i)…(vii) и вердикт; KONTROLI ok; SOSEDI ok», rc 0
EVIDENCE: DIAG ok; STUPENI: гипотез 3 ≥ 3, у каждой (i)…(vii) и вердикт: ok; KONTROLI 6 ok; SOSEDI 6 ok — rc 0

## G7 — замороженный протокол теста 2019: параметры ступеней и средний уровень Z̄ на строках 2019 постоянны и равны значению на 2018-12-31; пары только t⁺ ≤ 2018-12-31
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r4/diag/r4.py --check-frozen
EXPECT: «… ok», rc 0
EVIDENCE: параметры и Z̄ на строках 2019 постоянны и равны значению на 2018-12-31; закрытых пар у строк 2019 = на 2018-12-31: ok — rc 0

## G8 — карточки H5-15… (поля как H22-16) с числами эффекта из diag/STUPENI.csv
CHECK: python3 docs/plany/lgbm/gipotezy_h5_r4/diag/r4.py --check-cards
EXPECT: «карточек N; у каждой 9 разделов: ok; числа эффекта найдены: ok», rc 0
EVIDENCE: карточек 3; у каждой 9 разделов: ok; числа эффекта найдены: ok — rc 0

## ABANDON
(нет)

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
