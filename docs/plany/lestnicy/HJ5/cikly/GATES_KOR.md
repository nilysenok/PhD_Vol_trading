# GATES KOR — HJ5, циклы до коридора (Ж-349), 04.12.2026 00:1x–00:3x MSK

Команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lest`, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`. Файл гейтов записан по ходу работы (порядок и ожидания шагов — в `docs/plany/lestnicy/CIKLY_KORIDOR.md`, записаны дирижёром до счёта); EVIDENCE — фактический вывод запусков. Закрыто 12 из 12; ABANDON: 0; pending: 0.

## G1 — регистрация full ступеней без ряда раньше рядов; ряды в `KOR/`; числа реестра совпадают с таблицей
CHECK: `grep "LEST.KOR" docs/otchety/gl3v/REESTR.csv | cut -d, -f1,2,5,6,9,10`; `ls -lT data/regen/gl3v/LEST/HJ5/KOR/*.parquet`; `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_hj5_kor_real.py -k registered_before_series`
EXPECT: у P1 и L3 строка `reg` раньше `res`, время `reg` ≤ времени ряда, scope full, h 5; тест проходит
EVIDENCE: `reg,LEST.KOR.HJ5.P1.full,full,5,2026-12-04T00:14:53` → `res … 0.638609524894429`; `reg,LEST.KOR.HJ5.L3.full,full,5,2026-12-04T00:14:53` → `res … 0.7535188237118412`; ряды записаны 4 дек. 00:14:53 (разрешение — секунда: порядок «регистрация → расчёт» обеспечен кодом `need_reg` и тестом, не временем); тест: 1 passed (закрыт)

## G2 — выходы воспроизводятся командой из рядов, только чтение; прежние проверки не покраснели
CHECK: `python3 -m models_v2.gl3v.lest_hj5.kor --check`; `python3 -m models_v2.gl3v.lest_hj5.v1 --check`; `python3 -m models_v2.gl3v.lest_hj5.run --check`
EXPECT: `ok` у всех трёх
EVIDENCE: `LEST HJ5 KOR: циклы, ряды, регистрация и выходы совпадают с пересборкой: ok`; `LEST HJ5 V1: выбор, ряды, регистрация и выходы совпадают с пересборкой: ok`; `LEST HJ5: ряды, выходы и регистрация совпадают с пересборкой: ok` (закрыт)

## G3 — тесты листа
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_hj5_*.py`
EXPECT: все проходят (было 91 до работы)
EVIDENCE: `126 passed` (35 новых: `test_gl3v_lest_hj5_kor.py` 28 — правило коридора, граница, остановка, мутанты; `test_gl3v_lest_hj5_kor_real.py` 7 — записанные выходы против рядов) (закрыт)

## G4 — правило коридора: известный ответ на синтетической таблице, границы 0,703 и 0,740 входят; мутанты ловятся
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_hj5_kor.py -k "edges or stops or boundary or mutant"`
EXPECT: проходят; мутанты «остановка не срабатывает», «коридор по dev», «граница сдвинута» (×4, в т. ч. строгое неравенство), «расчёт без проверки регистрации», «переоценка реже 2 лет засчитана» — каждый падает на сценарии с известным ответом
EVIDENCE: все выбранные тесты passed в составе 126 passed (`test_mutant_stop_does_not_fire_is_caught`, `test_mutant_corridor_by_dev_instead_of_full_is_caught`, `test_mutant_shifted_boundary_is_caught[…]` ×4, `test_mutant_strict_inequality_is_caught`, `test_mutant_calculation_without_registration_check_is_caught`, `test_mutant_rare_reestimation_counted_is_caught`) (закрыт)

## G5 — прежние выходы не менялись
CHECK: `git diff --stat -- docs/plany/lestnicy/HJ5/rezultat | wc -l`; `git diff -- docs/otchety/gl3v/REESTR.csv | grep '^-' | grep -vc '^---'`
EXPECT: 0; 0 (реестр только дополнен)
EVIDENCE: 0; 0 (в реестре добавлено 4 строки: 2 пары reg/res; удалённых нет) (закрыт)

## G6 — выборка 2026, `data/fwd*`, `OTL` не открывались
CHECK: `grep -c "data/fwd\|OTL\|test_locked" models_v2/gl3v/lest_hj5/*.py`; тест `test_new_steps_registered_before_series…` (максимум даты рядов KOR ≤ 2025-12-31); `test_dates_after_2025_are_refused_and_no_series_is_written`
EXPECT: 0 совпадений в каждом файле; даты ≤ 2025-12-31; отказ при дате позже
EVIDENCE: 0 во всех 12 файлах пакета; тесты passed (закрыт)

## G7 — контроль воспроизведения: S1 и L2 из сохранённых рядов равны записанным до 1e-9; движок пересчитал S1
CHECK: строки «Контроли» в `docs/plany/lestnicy/HJ5/cikly/ITOG.md` (К1–К5)
EXPECT: все `ok`, расхождение ≤ 1e-9 (К1 — 1e-6)
EVIDENCE: К5: `S1 dev 0.380205135 / full 0.632373931; L2 dev 0.380576441 / full 0.643511139 против записанных; макс. расхождение 0.00e+00 (допуск 1e-9)`; К1 ok 0.00e+00; К2 S1 пересчитана — макс. |Δf| 0.00e+00; К2 L1(k=9) ≡ C1 ok; К3 ok; К4 ok (закрыт)

## G8 — числа CIKLY_HJ5.csv равны пересчёту из рядов
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_hj5_kor_real.py -k "cikly_numbers or old_numbers"`
EXPECT: М17 dev, М17 full, запас и «в коридоре» по всем 11 строкам совпадают с пересчётом (1e-6; запас 1e-4); подмена числа и вывода ловится; старые числа равны `STUPENI.csv` и `V1/OBHOD.csv`
EVIDENCE: 2 passed (закрыт)

## G9 — правило остановки и итог
CHECK: `head -1 docs/plany/lestnicy/HJ5/cikly/ITOG.md`; `grep stopped_at docs/plany/lestnicy/HJ5/cikly/MANIFEST_KOR.json`
EXPECT: ни одна из 11 ступеней не в 0,703–0,740 → пол L0a вне коридора; остановки нет
EVIDENCE: `Пол достигнут вне коридора: запас задан целью, упрощать некуда (пол L0a, М17 full 0.9332, коридор 0,703–0,740)`; `"stopped_at": null`; тест `test_corridor_verdict_by_recorded_numbers_and_itog_first_line` passed (закрыт)

## G10 — переоценка не реже раза в два года проверена по коду для каждой ступени
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_hj5_kor.py -k reestimation tests/test_gl3v_lest_hj5_kor_real.py -k reestimation`; столбец `переоценка_раз_в_лет` в `CIKLY_HJ5.csv`
EXPECT: k ≤ 2 и не меньше двух якорей на full у всех 11; k = 3 и k = 9 не допускаются
EVIDENCE: k = 1 у P1, P1k0, N2, N2k0, DW, DJ; k = 2 у L3, L2, L1, L0b, L0a; тесты passed; ступеней, не отвечающих условию, нет (закрыт)

## G11 — неизвестный флаг и повторный запуск отказывают без записи
CHECK: `python3 -m models_v2.gl3v.lest_hj5.kor --help; echo rc=$?`; `python3 -m models_v2.gl3v.lest_hj5.kor --run; echo rc=$?` (после записи выходов)
EXPECT: rc 2 и использование; `выходы циклов уже записаны (не перезаписываются)`, rc 1, файлы не изменены
EVIDENCE: `использование: --run | --check`, rc=2; `выходы циклов уже записаны (не перезаписываются)`, rc=1; `kor --check` после этого — ok (закрыт)

## G12 — объявление смены sha пакета
CHECK: `cat data/regen/gl3v/LEST/HJ5/CODE_CHANGE_KOR.json`; `python3 -c "from models_v2.gl3v.lest_hj5 import spec as S; print(S.code_sha())"`
EXPECT: `after` = текущий sha; `after_registration` = sha в строках реестра `LEST.KOR.HJ5.*`; изменены только `kor.py`, `kor_tab.py` (новые) и функции `run.after_change`, `v1.declared_after`
EVIDENCE: `after_registration` 1421bf18e86b42fb… = `code_sha` обеих строк реестра; `after` e681af108567b4bf… = текущий (после правки только пути проверки `kor.check` — порядок ключей контролей; числа, ряды и реестр не менялись; правка сделана после счёта и объявлена в файле); `git diff --stat -- models_v2`: `run.py` и `v1.py` по одной функции (закрыт)

## Реестр
закрыто 12 из 12; ABANDON: 0; pending: 0
