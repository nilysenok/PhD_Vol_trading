# Гейты А2 — центрирование: обзор без новых просмотров

Записано 06.12.2026 15:56 по `date`, до работы. Каталог скриптов —
`tmp/harj_centr_a/`. Все команды — из корня копии
`/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`.
EVIDENCE — прогон 06.12.2026 16:08 по `date`. Закрыто 8 из 8.

## G1. Таблица чувствительности по парам «одна ось»
CHECK: `python3 tmp/harj_centr_a/proverka.py g1`
EXPECT: `G1 ok`: в `CENTR/CHUVSTV_OSI.csv` каждая строка — пара
клеток кругов 7–11, различающихся ровно одной осью; шесть сдвигов
(п.п.) равны разности отклонений из `POD/K*/STUPENI.csv` до 1e-9;
все 61 клетка прочитаны; пары найдены перебором всех 61·60/2.
EVIDENCE: rc 0; «клеток в 61: 61; пар одной оси: 242 (перебор 242);
из них обе в 61: 207» / «G1 ok». (Перебор — по 67 клеткам: 61 + 6
клеток K6 справочно, флаг `obe_v_61`.)

## G2. Счётчики просмотров не изменились
CHECK: `shasum -a 256 docs/plany/harj/POD/SCHET.json`
EXPECT: `0e6b66dcbe2ee88982d65feeef8f82aab2982f731dfd8ab11e53ec94107e2905`
(записан 15:53 до работы; full 330, тест 2019 207, пар 204)
EVIDENCE: rc 0; `0e6b66dcbe2ee88982d65feeef8f82aab2982f731dfd8ab11e53ec94107e2905`
— совпало.

## G3. Возможности движка по четырём осям владельца (файл:строка)
CHECK: `python3 tmp/harj_centr_a/proverka.py g3`
EXPECT: `G3 ok`: каждая ссылка файл:строка из раздела 3
`OBZOR.md` существует и строка содержит названный фрагмент.
EVIDENCE: rc 0; «ссылок проверено: 23» / «G3 ok».

## G4. Роль фильтра по готовым рядам базовой
CHECK: `python3 tmp/harj_centr_a/proverka.py g4`
EXPECT: `G4 ok`: сумма замен по году и бумаге из
`tmp/harj_centr_a/filtr_god_bumaga.csv` = 141 / 50 / 32 (h1/h5/h22,
`POD/K11/STUPENI.csv`); М17 full по ряду = 0,488425 / 0,725221 /
0,882000 до 1e-6; без замен = `full_bez_zamen` STUPENI до 1e-9.
EVIDENCE: rc 0; «h1: замен 141; М17 0.488425; без замен 0.847077»,
«h5: замен 50; М17 0.725221; без замен 0.713093», «h22: замен 32;
М17 0.882000; без замен 0.909698» / «G4 ok».

## G5. Время счёта одной клетки
CHECK: `python3 tmp/harj_centr_a/proverka.py g5`
EXPECT: `G5 ok`: замер на одной уже посчитанной клетке K11.Jl15
(`tmp/harj_centr_a/zamer.json`) даёт ряды, побитно равные
`ITOG2/ryady/HARJ_K11.Jl15_h*.parquet` (f, repl) и
`_T2019_h*.parquet`; время — в файле; реестр и SCHET.json
не тронуты (G2).
EVIDENCE: rc 0; «счёт клетки 0.724 с; все побитно: True» / «G5 ok».

## G6. Сетка круга 12 и определение соседей записаны
CHECK: `grep -c '^## 6\|^## 7' docs/plany/harj/CENTR/OBZOR.md`
EXPECT: `2` (разделы «6. Сетка круга 12» и «7. Соседи»)
EVIDENCE: rc 0; `2`.

## G7. Таблицы в md не шире 60 знаков
CHECK: `python3 tmp/harj_centr_a/proverka.py g7`
EXPECT: `G7 ok` (строки `OBZOR.md` и `GATES_OBZOR.md`, начинающиеся
с `|`, не длиннее 60 знаков)
EVIDENCE: rc 0; «G7 ok».

## G8. Записано только в своём владении
CHECK: `git status --short -- docs/plany/harj models_v2 tests`
EXPECT: из новых или изменённых — только `docs/plany/harj/CENTR/`
(в нём мои три файла; чужие `GATES_*.md` других разделов — не мои)
и ничего в `models_v2`, `tests`
EVIDENCE: rc 0; изменённых отслеживаемых файлов — 0 (строк без `??`
нет). Новые: `CENTR/` (мои — `OBZOR.md`, `CHUVSTV_OSI.csv`,
`GATES_OBZOR.md`; там же чужие `GATES_DOKAZ.md`, `GATES_PAKET.md`,
`PAKET_OBZOR.md`), а также `CHTENIE/`, `OKNO/*`,
`models_v2/gl3v/harj_okno/`, `tests/test_gl3v_harj_okno_*.py` —
разделы А1 и К1 параллельных агентов. Расхождение с EXPECT по
чужим путям: мои скрипты пишут только в `CENTR/` и
`tmp/harj_centr_a/` (`grep -n "to_csv(\|write_text(\|to_parquet("
tmp/harj_centr_a/*.py` — 12 строк, все в эти пути).
