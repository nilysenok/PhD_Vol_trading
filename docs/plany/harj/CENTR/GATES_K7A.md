# GATES К7а — тексты кругов и соседей (круг 3 блока 8)

Задание: `docs/zadaniya/2026-12-06_harj_blok8_krug3.md`, раздел «К7а». Записано до работы; EVIDENCE заполнено после запуска (06.12.2026, по `date`).

## G1 — счётчики и STUPENI.csv кругов 12–16 прежние
CHECK: `python3 -c "import json;d=json.load(open('docs/plany/harj/CENTR/SCHET.json'));k=d['krugi']['16'];print(k['full_nakopl'],k['t2019_nakopl'])"`; `cd docs/plany/harj/CENTR && shasum -a 256 K1[2-6]/STUPENI.csv | diff - ../../../../tmp/harj_centr_k7a/stupeni_do.sha`
EXPECT: `4650 4527`; diff пуст (sha до и после равны)
EVIDENCE: `4650 4527`; diff пуст (STUPENI_SAME). Тексты пересобраны командой `--krug N --teksty` (без пересчёта; `--all` существующие тексты не переписывает и перед этим пересчитывает контроль и dev), `--reg` и `--all` не запускались; `SCHET.json` и реестр не менялись.

## G2 — `--check` кругов 12–16
CHECK: `OMP_NUM_THREADS=2 python3 -m models_v2.gl3v.harj_centr --krug N --check` для N = 12, 13, 14, 15, 16 по одному (фон; `tmp/harj_centr_k7a/check_all.sh`)
EXPECT: пять строк «…: ok», код 0
EVIDENCE: K12, K13, K14, K15, K16 — «карточка, регистрация, код, контроль, числа, ряды, счётчики и тексты совпадают с пересборкой: ok», код 0 (`tmp/harj_centr_k7a/check_N.log`, `check_N.rc`); K15 и K16 после переименования модулей К7а перезапущены — ok.

## G3 — тесты
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_centr_*.py`
EXPECT: все прошли; новые тесты `test_gl3v_harj_centr_bez_vybora.py` падают на мутантах (без списка кругов; без окна в ключе равенства; без проверки границы D; десять лет в среднем)
EVIDENCE: 186 passed (было 167 до правок; +19 новых). Мутанты убиты: `test_mutant_without_circle_list_caught`, `test_mutant_window_removed_from_tie_break_caught`, `test_mutant_edge_check_caught`, `test_mutant_ten_years_in_mean_caught`. Существующие тесты, утверждающие прежний текст, не найдены: правок существующих тестов нет.

## G4 — тексты кругов 15 и 16 не противоречат карточкам
CHECK: `head -1 docs/plany/harj/CENTR/K1[56]/{VYBOR,REZULTAT}.md`; `grep -n "Кандидат.*K15\." docs/plany/harj/CENTR/K1[56]/{VYBOR,REZULTAT}.md`
EXPECT: первая строка каждого из четырёх файлов — «Круг N — соседи, не отбор: кандидат по правилу — K14.L6250.J5-6-8-10-12.W62.U125 (круги отбора 12–14); базовая — K11.Jl15»; grep пуст
EVIDENCE: четыре первые строки совпали; grep пуст (код 1). Справочная строка «силы не имеет (карточка круга)» — в `VYBOR.md` п. 7 и в `REZULTAT.md`.

## G5 — PERIOD_B.md и ITOG_CENTR.md собраны модулем; числа второй клетки равны K15/PERIOD_B.csv
CHECK: `python3 -m models_v2.gl3v.harj_centr --period-md` и `--itog`; тест `test_period_numbers_equal_csv`, `test_itog_centr_has_counters_rule_and_three_versions`
EXPECT: оба файла записаны; числа равны до 1e-9 (в тексте — 6 знаков); текст файлов равен выводу модуля
EVIDENCE: `PERIOD_B.md` (102 строки, ширина таблиц ≤ 58) и `ITOG_CENTR.md` (107 строк, ≤ 59) записаны; тесты прошли. Среднее девяти годовых: функция `mean9` воспроизводит `ITOG2/PERIOD_CHISLA.csv` базовой до 1e-9 (`test_mean_of_nine_years_equals_base_csv`); кандидат — 0,482954 / 0,753361 / 0,934653, как в прежнем `PERIOD_B.md`.

## G6 — таблицы не шире 60 знаков
CHECK: тест `test_all_changed_tables_within_60` (`K12…K16/{VYBOR,REZULTAT}.md`, `PERIOD_B.md`, `ITOG_CENTR.md`)
EXPECT: 0 строк таблиц шире 60 знаков
EVIDENCE: тест прошёл; в `DVIZHOK.md` правлена только текстовая часть (таблица команд в нём шире и раньше, не менялась по форме).
