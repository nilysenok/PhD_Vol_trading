# GATES — блок 11, раздел КП: итоговый пакет новой базовой, ряды, записка

Задание: `docs/zadaniya/2026-12-06_harj_blok11.md`, раздел КП. Записано до работы (06.12.2026, 22:4x по `date`); EVIDENCE снимается после последней правки кода. Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`, `OMP_NUM_THREADS=2`, один счётный процесс. Список sha до работы: `tmp/harj_paket_b11/sha_do.txt`.

## G1 — ряды
CHECK: `python3 tmp/harj_paket_b11/g1_ryady.py`
EXPECT: «G1: ок» — 48 прежних файлов (24 K11.Jl15 в `ITOG2/ryady/`, 24 K14 в `KANDIDAT/ryady/`) с прежним sha256; 24 файла K14 в `ITOG2/ryady/` и 6 файлов `ITOG2/ryady_2026/` побайтно равны файлам `KANDIDAT/`
EVIDENCE: «G1: ок»; в снимке 87 файлов расхождений 0; копий K14 в ITOG2 — 30.

## G2 — `--check` пакетов
CHECK: `python3 -m models_v2.gl3v.harj_itog2.i2_komanda --check`; `python3 -m models_v2.gl3v.harj_gl3.g3_komanda --check`; те же команды с `--versiya ID --ryady КАТАЛОГ --check КАТАЛОГ_ВЫХОДА` для K11.Jl15 (`SRAVN_K11/`) и второй клетки (`KANDIDAT2/`)
EXPECT: `check: ок` ×6, код 0
EVIDENCE: `check: ок` ×6 (ITOG2 i2/g3 по умолчанию; SRAVN_K11 i2/g3; KANDIDAT2 i2/g3 — последним шагом после пересборки).

## G3 — шесть чисел
CHECK: `python3 tmp/harj_paket_b11/g3_chisla.py`
EXPECT: «G3: ок» — шесть чисел `ITOG.md` и `PERIOD_CHISLA.csv` равны `CENTR/K14/STUPENI.csv` (запись CENTR — шесть знаков), период до 03.02.2026 равен `CENTR/K14/PERIOD_B.csv`
EVIDENCE: «G3: ок»; наибольшее расхождение с STUPENI.csv 3.83e-07 (запись в шесть знаков), PERIOD_B — в 1e-9.

## G4 — ширина таблиц
CHECK: `python3 tmp/harj_paket_b11/shirina.py`
EXPECT: шире 60 знаков — 0 в `ITOG2/*.md`, `ITOG2/ryady*/README.md`, `GLAVA3/*.md`, `SRAVN_K11/**/*.md`, `ZAPISKA_CHATAM.md`, `ITOG/DLYA_POTREBITELEJ.md`; число таблиц > 0
EVIDENCE: «G4: ок»; 24 файла, 2359 строк таблиц, шире 60 — 0.

## G5 — тесты
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_paket_bazovaya.py`; затем `python3 -m pytest -q tests/test_gl3v_harj_itog2_*.py tests/test_gl3v_harj_gl3_*.py tests/test_gl3v_harj_paket_*.py tests/test_gl3v_harj_kandidat_paket.py`
EXPECT: новые прошли, мутанты падают; в остальных — прошли, либо названы тесты, утверждающие прежнюю базовую (не правятся)
EVIDENCE: НЕ ЗАКРЫТ ПОЛНОСТЬЮ. `tests/test_gl3v_harj_paket_bazovaya.py` — 11 passed. Прогон itog2_*, gl3_*, paket_*, kandidat_paket: 153 passed, 22 failed, 1 error — красные старые тесты (утверждают прежнюю базовую K11.Jl15 или прежний набор файлов ITOG2; не правлены по запрету): itog2_check::test_check_passes_and_writes_nothing; itog2_ryady (4); itog2_sravn::test_built_table_base_rows_equal_base_tables_and_svod; gl3_vyhody (7 + error test_assemble_controls); paket_shirina (4); paket_versii (2: test_csv_headers_name_the_version, test_role_first_lines_and_mutant_swapped_roles); kandidat_paket (3).

## G6 — слова в текстах
CHECK: `python3 tmp/harj_paket_b11/g6_slova.py`
EXPECT: в `ITOG2/ITOG.md`, `GLAVA3/GLAVA3.md`, `ZAPISKA_CHATAM.md` нет «K11.Jl15 — базовая» и слова «кандидат» о K14; статус «базовая (решение владельца 06.12.2026, блок 11)» есть; абзацев `OKNO/OTVET.md` нет
EVIDENCE: «G6: ок».

## G7 — чужое не тронуто
CHECK: `git status --short -- models_v2/gl3v/harj_centr docs/plany/harj/CENTR docs/plany/harj/KANDIDAT docs/plany/harj/OKNO docs/plany/harj/OKNO2 models_v2/gl3v/harj_okno models_v2/gl3v/harj_pod models_v2/gl3v/harj_k3 models_v2/gl3v/harj_h1 models_v2/gl3v/common` и `git diff --stat -- docs/plany/harj/ITOG2/OTCHET_BLOK8.md`
EXPECT: пусто
EVIDENCE: изменённых (не `??`) файлов в охраняемых путях нет; неотслеживаемые `CENTR/PROVERKA_K16.csv`, `OKNO2/*` — чужие, не мои.
