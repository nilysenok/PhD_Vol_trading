# GATES — L9a итоговый отчёт владельцу по подходу A (OTCHET_A.md), kodir, 04.12.2026

Задание: `docs/plany/diap/zadaniya/L9a_otchet.md`. Команды — из корня копии `PhD_Vol_trading_gl3v_diap`.

## G1 — отчёт собирается одной командой
CHECK: python3 scripts/diap/l9_otchet.py
EXPECT: код 0, файл `docs/plany/diap/OTCHET_A.md` записан
EVIDENCE: «записан …/docs/plany/diap/OTCHET_A.md», rc=0; 363 строки

## G2 — `--check` даёт OK; порча одного числа в копии (вне репозитория, `--fajl`) даёт код 1
CHECK: python3 scripts/diap/l9_otchet.py --check; затем копия отчёта в каталоге сессии с изменённым числом (1,279 → 1,297 в таблице 1): python3 scripts/diap/l9_otchet.py --check --fajl <копия>; test $? -eq 1
EXPECT: первая — OK, код 0; вторая — код 1
EVIDENCE: первая: «OK», rc=0; вторая: «РАСХОЖДЕНИЕ: строка 13 … 1,297 … 1,279», rc=1

## G3 — тесты l9
CHECK: python3 -m pytest tests/diap -q -k l9
EXPECT: passed, 0 failed (формат чисел; таблица 1 равна l6_svod.csv; 17 строк на стратегию в таблице 3; отказ без входной таблицы; мутации)
EVIDENCE: 17 passed, 144 deselected (код 0). Мутации в тестах: перепутанный знак в l6_svod ловится сверкой таблицы 1; порча числа в файле — `--check` код 1; смена таблицы — `--check` код 1; нет таблицы — код 2; 16 строк вместо 17 — отказ

## G4 — вне раздела «Где лежит» нет чисел с десятичной точкой
CHECK: sed '/^## 8\. Где лежит/,$d' docs/plany/diap/OTCHET_A.md | grep -c -E '[0-9]\.[0-9]'
EXPECT: 0 (grep при нуле совпадений возвращает код 1; число 0 — вывод)
EVIDENCE: 0 (grep вернул 1 — нет совпадений). Даты в отчёте написаны словами, иначе «03.01.2022» давало бы совпадения. Тот же запрет проверяет `test_net_chisel_s_tochkoj_vne_gde_lezhit`

## G5 — в рабочей копии из моих — только файлы владения
CHECK: git status --short -uall
EXPECT: из новых/изменённых мной: scripts/diap/l9_*.py, tests/diap/test_l9_*.py, docs/plany/diap/OTCHET_A.md, docs/plany/diap/GATES_L9a.md
EVIDENCE: мои: GATES_L9a.md, OTCHET_A.md, scripts/diap/l9_{format,otchet,razdely_a,razdely_b}.py, tests/diap/test_l9_otchet.py. Остальное в статусе (l6_raschet, l6_vhod, l7_ocenka, l7_otbory, l7_stavka, a_obshchee.py, GATES_L9b.md, vyhod/) — другого агента, не мои

## ABANDON (только с причиной; гейт не удалять и не переписывать)
—

## Реестр
закрыто 5 из 5; ABANDON: 0; pending: 0
