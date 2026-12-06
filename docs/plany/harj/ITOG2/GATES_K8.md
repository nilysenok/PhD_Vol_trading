# GATES — блок 11, раздел К8: возврат четырёх отступлений автора

Задание: `docs/zadaniya/2026-12-06_harj_blok11.md`, раздел К8; источник — `GATES_T5.md`, «Отступления автора», п. 1, 2, 3, 5. Записано до работы (07.12.2026, по `date`). Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`, `OMP_NUM_THREADS=2`, один счётный процесс. Скрипты проверок — `tmp/harj_paket_k8/`. Тесты не правятся; новых кругов отбора нет.

## G1 — числа K11.Jl15 «без фильтра» 2026
CHECK: `python3 tmp/harj_paket_k8/g1_chisla.py`
EXPECT: «G1: ок» — в `SRAVN_K11/PERIOD_USTOJCH.csv` строк с исключено = 2026 две (с фильтром и без); `PERIOD_USTOJCH.csv` и `PERIOD_FILTR.csv` пакета равны прежним из `git show 027964b2c:docs/plany/harj/ITOG2/…` во всех числовых столбцах (кроме первой строки-шапки); `М17_без_замен_А` непусто во всех 9 строках
EVIDENCE: «G1: ок». Сверены 6 таблиц (PERIOD_CHISLA, D, GODA, FILTR, USTOJCH, BUMAGI) с `027964b2c:ITOG2/`: равны побайтно (BUMAGI — без столбца `dev`, он в пакете по рядам версии пуст: ряда dev у пакета нет, отступление). Строк «исключено 2026» — 2; `М17_без_замен_А` непусто 9 из 9 (янв–фев 2026: h1 0.634280, h5 0.587184, h22 0.711525; до 03.02.2026: 0.844714 / 0.711911 / 0.909272). Ряд: `tmp/harj_paket_k8/k11_y2026.py` — якорь 2026 движком `harj_pod` (`i2_g26.engine`), f равен сохранённому ряду побитно (0.0e+00), `f_nof` добавлен в `data/regen/.../SRAVN_K11/K11.Jl15.Y2026_h*.parquet`.

## G2 — пример кода ряда d_t в README
CHECK: `python3 tmp/harj_paket_k8/g2_primer.py`
EXPECT: «G2: ок» — в `ITOG2/ryady/README.md` есть блок кода с d_t (Дибольд — Мариано, базовая против K11.Jl15); скрипт достаёт блок и исполняет его; сумма ряда равна разности М17 и `DM_S_K11.csv`; блок в sha-списке не искажён
EVIDENCE: «G2: ок». Блок исполнен из корня: len 2325, сумма −0.019400 = М17(K11.Jl15) − М17(K14.W62) = `разность_М17` в `DM_S_K11.csv` = комментарий `print`; мутант без `a` — NameError; мутант «знак» — сумма +0.019400 ≠ записи. Блок в `ITOG2/ryady/README.md` ровно один (с `d_t` и `merge`).

## G3 — шапки csv и контроли `ctl` главы 3
CHECK: `python3 tmp/harj_paket_k8/g3_shapki.py`
EXPECT: «G3: ок» — в каждом csv `GLAVA3/` и `SRAVN_K11/` (T3_*.csv) есть строки `# git:` (коммит) и sha кода `g3_*.py`; `assemble()` отдаёт `ctl` с ключами якорь 2025 против рядов, пересчёт якоря 2026 движком, обучающие пары ≤ 2024-12-31 и цель ≤ 2025-12-31; все ok
EVIDENCE: «G3: ок» (17 проверок): в 4 csv `GLAVA3/` шапка — статус, `# git:`, `# код harj_gl3 (sha256 g3_*.py)`, версия; в `GLAVA3.md` — раздел 7 и строка `git:`; `ctl`: якорь 2025 против рядов 0.0e+00, якорь 2026 против ряда 0.0e+00 (442 / 374 / 85), обучение: пары ≤ 2024-12-30, цель ≤ 2025-02-04; `--check` код 0 и ничего не пишет; мутанты: другой git — не расхождение; другой sha кода, правка числа контролей — расхождение; f якоря 2025 и 2026 ×1.0001, граница обучения 2025-01-02 — AnchorError.

## G4 — `--check` не зависит от формы пути
CHECK: `python3 tmp/harj_paket_k8/g4_put.py`
EXPECT: «G4: ок» — `i2_komanda` и `g3_komanda` `--versiya K11.Jl15 … --check` с абсолютным и с относительным каталогом рядов и выхода — код 0 «check: ок» во всех четырёх сочетаниях; то же для второй клетки; мутант (одна буква в README) — код 1
EVIDENCE: «G4: ок». K11.Jl15 и вторая клетка, i2 и g3: отн/отн, абс/абс, отн/абс, абс/отн, относительный от `docs/` — во всех код 0 «check: ок»; в `VERSIYA.json` и README пакетов абсолютного пути нет; мутант (буква в `SRAVN_K11/ryady/README.md`) — код 1 во всех четырёх формах. Причина: `i2_versiya` хранил путь как задан; теперь `i2_spec.shown()` — путь от корня репозитория. Побочно: README и `VERSIYA.json` базовой хранили абсолютный путь рабочей копии — теперь относительный.

## G5 — пакеты и чужое
CHECK: `i2_komanda --check`; `g3_komanda --check`; версии K11.Jl15 и вторая клетка (i2 и g3, `--versiya … --check`); `python3 tmp/harj_paket_k8/g1_ryady48.py` (sha 48 прежних файлов рядов); `python3 -m models_v2.gl3v.harj_pril --check`; `git status --short -- models_v2/gl3v/harj_centr … ` (охраняемые пути)
EXPECT: `check: ок` ×6; «48 файлов, sha прежние»; `harj_pril --check` ok (или пересобран `--build`); охраняемые пути без изменений
EVIDENCE: `check: ок` ×6 (ITOG2 i2 и g3; SRAVN_K11 i2 и g3; KANDIDAT2 i2 и g3); `g1_ryady48.py`: «G5-ряды: ок — 48 файлов, sha прежние» (24 K11.Jl15 равны 027964b2c и HEAD, 24 K14 равны HEAD, копии в ITOG2 равны KANDIDAT); `harj_pril --check`: «ok; 9 файлов (8 + README), пересборка совпала побайтно» (пересборка не нужна); охраняемые пути `git status` пусты; `OTCHET_BLOK8.md`, `OKNO/OTVET.md` — без изменений. Пакет `SRAVN_K11/` пересобран обеими командами `--versiya … --out` (изменились: ITOG.md, PERIOD_FILTR*, PERIOD_USTOJCH, T3_*, GLAVA3.md — в T3_* и GLAVA3.md только sha входов Y2026, т.к. файл ряда получил столбец `f_nof`).

## G6 — ширина таблиц
CHECK: `python3 tmp/harj_paket_b11/shirina.py`
EXPECT: шире 60 знаков — 0
EVIDENCE: «файлов 26, строк таблиц 2388, шире 60: 0».

## Тесты (справка, не гейт)
`pytest` itog2_*, gl3_*, paket_*, kandidat_paket: 195 passed, 3 failed (286 с). Три красных — тесты, которые утверждают именно отступление автора (правит тестировщик, Т6): `gl3_vyhody::test_header_has_no_volatile_line…[K14]` (утверждает «в шапке нет git и sha кода»); `paket_shirina::test_readme_example_runs…[ITOG2]` (ждёт 2 блока с `v_m17`, теперь 3 — добавлен блок d_t); `paket_versii::test_comparison_pack_k11_keeps_both_2026_rows…` (strict xfail — теперь проходит, XPASS).
