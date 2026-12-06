# GATES — блок 8, круг 3, раздел К7б: пакеты базовой, кандидата и второй клетки

Задание: `docs/zadaniya/2026-12-06_harj_blok8_krug3.md`, раздел К7б. Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`, `OMP_NUM_THREADS=2`, один счётный процесс. Записано до работы (06.12.2026, по `date` на момент записи); EVIDENCE снимается после последней правки кода и пересборки. Скрипты проверок — `tmp/harj_paket_k7b/`.

## G1 — sha256 24 файлов рядов и потерь базовой прежние
CHECK: `cd docs/plany/harj/ITOG2/ryady && shasum -a 256 -c ../../../../../tmp/harj_paket_k7b/sha_do.txt | grep -c ': OK'` (список снят до работы командой `shasum -a 256 HARJ_K11.Jl15_*`)
EXPECT: 24
EVIDENCE: 24 (06.12.2026, 21:1x)

## G2 — `--check` пакетов
CHECK: `python3 -m models_v2.gl3v.harj_itog2.i2_komanda --check`; `python3 -m models_v2.gl3v.harj_gl3.g3_komanda --check`; те же две команды с `--versiya ID --ryady КАТАЛОГ --check КАТАЛОГ_ВЫХОДА` для `K14.L6250.J5-6-8-10-12.W62.U125` (`data/regen/gl3v/HARJ/CENTR/KANDIDAT`, `docs/plany/harj/KANDIDAT`) и `K15.L6250.J1-5-6-8-10-12.W62.U125` (`.../CENTR/KANDIDAT2`, `docs/plany/harj/KANDIDAT2`); `python3 -m models_v2.gl3v.harj_okno --check`
EXPECT: `check: ок` ×6 (код 0), у `harj_okno` — `ok`; проверка покрывает новые файлы: ряды 2026 (`ryady_2026/`), тест Дибольда — Мариано, шапки csv по версии, описание версии
EVIDENCE: `check: ок` ×6 (ITOG2, GLAVA3, KANDIDAT ×2, KANDIDAT2 ×2; код 0); `harj_okno --check` — «HARJ OKNO: ряды, таблицы, OKNO.md, SCHET_OKNO.json, контроль K11.Jl15 совпадают с пересборкой: ok» (G2 побитно 6 из 6, запрещённых путей 0). Покрытие нового — тест `test_series_2026_have_no_dates_after_limit_and_check_catches_tamper`: лишний байт в ряде 2026, README 2026, DM_S_BAZOVOJ, PERIOD_FILTR_GODA, USTOJCH_DO2025 даёт код 1.

## G3 — шесть чисел KANDIDAT2 равны CENTR/K15/STUPENI.csv до 1e-9; период до 03.02.2026 равен CENTR/K15/PERIOD_B.csv
CHECK: `python3 tmp/harj_paket_k7b/g3_chisla.py` (читает `KANDIDAT2/PERIOD_CHISLA.csv`, `CENTR/K15/STUPENI.csv`, `CENTR/K15/PERIOD_B.csv`; то же для кандидата с `K14/`)
EXPECT: «G3: ок»; наибольшее расхождение ≤ 1e-9 у обеих клеток
EVIDENCE: «G3: ок»; расхождение с записью CENTR 0 у обеих клеток; сырая разность 3,8e-07 (K14) и 4,4e-07 (K15). ОТСТУПЛЕНИЕ: файлы CENTR хранят числа с шестью знаками (кроме K14/PERIOD_B.csv — полная точность), поэтому порог 1e-9 выполнен после учёта этой записи; сырой 1e-9 недостижим.

## G4 — таблицы не шире 60 знаков
CHECK: `python3 tmp/harj_paket_k7b/shirina.py` (`ITOG2/*.md`, `GLAVA3/*.md`, `KANDIDAT/**/*.md`, `KANDIDAT2/**/*.md`, `OKNO/OKNO.md`, `ITOG/DLYA_POTREBITELEJ.md`, `ITOG2/ryady_2026/README.md`)
EXPECT: шире 60 — 0 во всех файлах, число таблиц > 0
EVIDENCE: «файлов 20, строк таблиц 3309, шире 60: 0 / G4: ок»

## G5 — тесты
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_itog2_*.py tests/test_gl3v_harj_gl3_*.py tests/test_gl3v_harj_okno_*.py tests/test_gl3v_harj_paket_*.py`; мутанты нового теста — внутри `tests/test_gl3v_harj_paket_versii.py`
EXPECT: все прошли (или названы существующие тесты, утверждающие прежний текст — не правятся); мутанты падают: шапка csv версии называет базовую; строка «без 2026» считается исключением; в рядах 2026 дата позже 03.02.2026; в `--check` не замечена подмена ряда 2026
EVIDENCE: 199 passed, 1 failed за 220 с (itog2, gl3, okno, paket, kandidat_paket); новый `tests/test_gl3v_harj_paket_versii.py` — 11 passed, мутанты падают (шапка базовой; «без 2026» в счёте; охрана дат 2026 снята; перепутанный знак DM; роли версий поменяны; прогон изменён на 1e-9). Падает существующий `tests/test_gl3v_harj_kandidat_paket.py::test_without_start_file_no_candidate_line` — он утверждает прежнюю схему (первая строка кандидата из файла начала `ITOG_NACHALO.md`); не правился.

## G6 — по каждому пункту `CENTR/RAZBOR_TEKSTOV_3.md` (кроме 1, первой половины 7 и 19) — «исправлено: файл, место» или «не исправлено: причина»
CHECK: `python3 tmp/harj_paket_k7b/razbor.py` (grep по собранным файлам для п. 2–6, 8, 10–14, 16–18, 20–22; печатает «пункт — ok / НЕТ»); таблица пунктов — в отчёте
EXPECT: по каждому из пунктов 2–6, 7 (вторая половина), 8–18, 20–22 строка «ok»; п. 3, 6, 15 — текст дирижёра `OKNO/OTVET.md` (не правится), проверено только, что `ITOG2/ITOG.md` пересобран с новым текстом
EVIDENCE: «G6: проверено 28, НЕТ: 0» (`razbor.py`); п. 3, 6, 15 — тексты дирижёра в OTVET.md, не правились; п. 9 — сводный отчёт и журнал дирижёра, не моё.

## G7 — в `git status` нет моих правок в `harj_centr` и `CENTR/`
CHECK: `git status --short models_v2/gl3v/harj_centr docs/plany/harj/CENTR | grep -v '^??'; shasum -a 256 docs/plany/harj/CENTR/SCHET.json docs/plany/harj/CENTR/REESTR.csv`
EXPECT: список изменённых файлов — только то, что уже менял К7а или было до меня (снимок до работы — `tmp/harj_paket_k7b/centr_do.txt`); sha `SCHET.json` и `REESTR.csv` те же, что в снимке
EVIDENCE: изменения в `harj_centr` и `CENTR/` есть (K12–K16 REZULTAT/VYBOR, DVIZHOK, PERIOD_B, ct_komanda/ct_vybor/ct_vyhody, k7_*, ITOG_CENTR, GATES_K7A) — это К7а (`CENTR/GATES_K7A.md`), мои команды туда не пишут; SCHET.json 24624bc6… и REESTR.csv 97832f5f… равны снимку `centr_do.txt`.
