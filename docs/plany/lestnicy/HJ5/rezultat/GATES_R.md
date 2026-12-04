# GATES_R — расчётчик лестницы HJ5 по В2, 03.12.2026 (корень: копия `PhD_Vol_trading_gl3v_lest`, ветка `gl3-v-lestnicy`). Команды — из корня копии; перед ними `export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONWARNINGS=ignore`.

## G1 — 13 пар зарегистрированы до счёта (5 новых ступеней + 8 вариантов `.0`), строки результатов дописаны
CHECK: `grep -c '^reg,UPR12.HJ5' docs/otchety/gl3v/REESTR.csv; grep -c '^res,UPR12.HJ5' docs/otchety/gl3v/REESTR.csv`
EXPECT: 13; 13
EVIDENCE: 13; 13 (регистрация 23:10:04, результаты 23:10:21; пар (id, h) 3500 → 3513, N программы 40181 → 40194 — `data/regen/gl3v/LEST/HJ5/REGISTRATION.json`)

## G2 — регистрация раньше рядов, sha карточки и кода совпадают с зарегистрированными, выходы пересобираются из рядов побайтно
CHECK: `python3 -m models_v2.gl3v.lest_hj5.run --check; echo rc=$?`
EXPECT: `LEST HJ5: ряды, выходы и регистрация совпадают с пересборкой: ok`, rc=0
EVIDENCE: `LEST HJ5: ряды, выходы и регистрация совпадают с пересборкой: ok`, rc=0 (после правки пути проверки, `CODE_CHANGE.json`, см. REZULTAT.md и отчёт)

## G3 — контроли воспроизведения: метрика на готовых рядах до 1e-6, S1 и вложение L1(k = 9) ≡ C1 до 1e-9
CHECK: `python3 -m models_v2.gl3v.lest_hj5.run --controls; echo rc=$?`
EXPECT: пять строк `ok:`, rc=0; расхождения 0
EVIDENCE: К1 база E2P6+КЛ1 dev 0.374427 full 0.643916, S1 dev 0.380205 full 0.632374, макс. расхождение 0.00e+00; К2 S1 |Δf| 0.00e+00; К2 L1(k=9) ≡ C1 |Δf| 0.00e+00; К3 9 записанных ступеней |Δ М17 dev| 0.00e+00, КЛ совпали; К4 сырые E2P6k0/E1k0 full 0.773552/0.758264 = FIX; rc=0

## G4 — тесты пакета (карточка = код, таблица решения В2, PIT, устойчивость на известном ответе, регистрация и отказы, сквозной прогон)
CHECK: `python3 -m pytest -q -p no:cacheprovider -W ignore tests/test_gl3v_lest_hj5_*.py`
EXPECT: все passed, 0 failed
EVIDENCE: `58 passed` (card 9, crit 18, pit 9, stats 9, run 8, e2e 5)

## G5 — мутанты пойманы: «закрыто + 1», «ворота по dev вместо full», «порог В2 сдвинут» (4 порога), «ступень без J допущена», подмена числа/знака, перепутанный знак потери
CHECK: `python3 -m pytest -q -p no:cacheprovider -W ignore tests/test_gl3v_lest_hj5_crit.py tests/test_gl3v_lest_hj5_pit.py tests/test_gl3v_lest_hj5_card.py tests/test_gl3v_lest_hj5_stats.py -k "mutant or mutation or caught or missing_member or boundaries"`
EXPECT: passed, 0 failed
EVIDENCE: `13 passed, 32 deselected`; мутанты: `test_mutant_closed_plus_one_is_caught_by_pit_check[k=1,2]`, `test_pit_check_is_on_the_real_forecast_path`, `test_future_targets_do_not_change_earlier_forecasts_and_mutant_is_caught[S1,DW]`, `test_mutant_gate_by_dev_instead_of_full_is_caught`, `test_mutant_shifted_b2_threshold_is_caught[MIN_TICKERS,MIN_YEARS,LIM_PCT,GATE]`, `test_mutant_step_without_j_admitted_is_caught`; в e2e — подмена числа в таблице и отчёте, изменённый ряд, ряд раньше регистрации

## G6 — выборка 2026 не открывалась: код пакета не обращается к `fwd`, `OTL`, `test_locked`, `.env`; ряды ≤ 31.12.2025; отказ при дате позже
CHECK: `grep -rnE "fwd|OTL|test_locked|\.env" models_v2/gl3v/lest_hj5/*.py; echo grep_rc=$?`; максимальная дата в 30 рядах `data/regen/gl3v/LEST/HJ5/*.parquet`; тесты `test_guard_refuses_dates_after_2025`, `test_reader_does_not_materialise_2026_rows`
EXPECT: grep_rc=1 (совпадений нет); максимум даты ≤ 2025-12-31; тесты passed
EVIDENCE: grep_rc=1; max date 2025-12-30 (30 файлов); тесты passed

## G7 — выходы в `rezultat/`: STUPENI.csv (24 строки), RESHENIE.csv (В2 решает; В1, В3 — справочно), GODA_BUMAGI.csv, REZULTAT.md (первая строка — выбранная ступень по В2), MANIFEST.json
CHECK: `head -1 docs/plany/lestnicy/HJ5/rezultat/REZULTAT.md; ls docs/plany/lestnicy/HJ5/rezultat`
EXPECT: «Выбрана по В2: …»; пять файлов + GATES_R.md
EVIDENCE: `Выбрана по В2: UPR8.HJ5.P5 (P5), М17 full 0.6423 (цель 0.74, ворота 0.7178), М17 dev 0.3768`; GODA_BUMAGI.csv, GATES_R.md, MANIFEST.json, RESHENIE.csv, REZULTAT.md, STUPENI.csv

## G8 — реестр только дополнен, файлы выпуска не тронуты
CHECK: `git diff docs/otchety/gl3v/REESTR.csv | grep -c '^-[^-]'; git status --short docs/otchety/gl3v models_v2 | grep -v lest_`
EXPECT: 0; единственная строка ` M docs/otchety/gl3v/REESTR.csv`
EVIDENCE: 0; ` M docs/otchety/gl3v/REESTR.csv`

## G9 — число процессов ≤ 3; запрещённые команды не использовались
CHECK: РУЧНОЙ — команда не выражает историю запусков: все расчёты — один процесс Python с `OMP_NUM_THREADS=2`; не запускались `scripts/gl3v_check.sh`, `--freeze`, pytest с `-o`/`-c`/`--noconftest`, `killall`, сеть
EXPECT: соблюдено
EVIDENCE: соблюдено (ручной гейт)

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0 (независимая проверка — раздел П, отдельный лист; не входит в гейты расчётчика)
