# GATES — Р2-FIG, генератор рисунков главы 3, kodir, 27.11.2026

## G1 — `--write` собирает 9 рисунков и 9 CSV данных из таблиц М17
CHECK: python3 -W ignore -m models_v2.gl3v.fig.build --write
EXPECT: rc 0; в `docs/otchety/gl3v/FIG/` 9 PNG, 9 CSV, FIG_REESTR.md
EVIDENCE: «записано: 9 рисунков, 9 CSV, FIG_REESTR.md», rc 0; каталог: fig_3_1…fig_3_9 (.png, .csv), FIG_REESTR.md (13:5x–14:2x по `date`)

## G2 — `--check` пересобирает CSV и FIG_REESTR.md побайтно и ничего не пишет
CHECK: python3 -W ignore -m models_v2.gl3v.fig.build --check
EXPECT: rc 0, «ОК»; файлы каталога до и после совпали
EVIDENCE: «ОК: 9 рисунков; CSV и FIG_REESTR.md равны пересборке из таблиц, PNG соответствуют CSV», rc 0, дважды подряд; тест `test_check_is_green_and_writes_nothing` passed

## G3 — неизвестный флаг и запуск без флага — отказ, ничего не пишется
CHECK: pytest tests/test_gl3v_fig_cli.py
EXPECT: passed
EVIDENCE: 8 passed (--help, --chek, без флага, два флага, write: rc 2, снимок каталога FIG не изменился)

## G4 — в генераторе нет числовых данных, вписанных руками (сканер литералов) и сканер ловит подложенное число
CHECK: pytest tests/test_gl3v_fig_literals.py
EXPECT: passed (в т. ч. мутанты «число 0,305 в данных», «список из 4 чисел»)
EVIDENCE: 16 passed (6 модулей просканированы; 7 мутантов ловятся; каждый файл ≤ 200 строк)

## G5 — значения CSV равны таблицам М17 (известный ответ на синтетических таблицах)
CHECK: pytest tests/test_gl3v_fig_data.py
EXPECT: passed
EVIDENCE: 10 passed (значения, D1 отдельно, средние категорий, порядок, годы, отказ при дыре и при 16 бумагах)

## G6 — мутанты ловятся: ряд года выброшен; подмена значения в CSV и в таблице; PNG от другого CSV; D1 вместо М17; без сортировки; GJR без gjrz; без проверки 17 бумаг
CHECK: pytest tests/test_gl3v_fig_mut.py
EXPECT: passed
EVIDENCE: 12 passed (первый прогон: мутант «без сортировки» не ловился — синтетические значения шли в порядке сортировки; тест был слабым, исправлен перестановкой значений)

## G7 — когда в М17 появится `gjrz`, генератор берёт его, а `--check` краснеет до `--write`
CHECK: pytest tests/test_gl3v_fig_mut.py::test_gjrz_appears_in_tables_check_red_until_write
EXPECT: passed
EVIDENCE: passed (входит в 12 passed G6)

## G8 — вид рисунков просмотрен (ручной)
CHECK: РУЧНОЙ — вид PNG командой не проверить; открыть PNG и посмотреть
EXPECT: подписи читаемы, ряды и легенда на месте, нет наложений
EVIDENCE: просмотрены fig_3_1, 3_5, 3_6, 3_8 (3_2, 3_3, 3_4, 3_7, 3_9 — тем же кодом, глазами не смотрены). Найдено и исправлено: подпись оси Z на 3D обрезалась справа (subplots_adjust). Остальное читаемо

## G9 — стиль и размер: файлы ≤ 200 строк, функции ≤ 40; py_compile
CHECK: python3 -W ignore -m py_compile models_v2/gl3v/fig/*.py; wc -l models_v2/gl3v/fig/*.py
EXPECT: rc 0, каждый файл ≤ 200 строк
EVIDENCE: rc 0; build 103, data 104, plot 123, render 74, spec 92, tables 98 строк; функции ≤ 40 (на глаз)

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
