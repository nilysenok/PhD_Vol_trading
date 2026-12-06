# GATES — КПР: приложение к главе 3 и сводка под новую базовую, kodir, 06.12.2026 23:11 (закрыто 23:33 по `date`)

Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`, `OMP_NUM_THREADS=2`.

## G1 — восемь файлов и README есть, `--check` → ok
CHECK: python3 -m models_v2.gl3v.harj_pril --check
EXPECT: ok; 9 файлов (P_a … P_z, README), пересборка совпала побайтно
EVIDENCE: «ok; 9 файлов (8 + README), пересборка совпала побайтно», код возврата 0 (23:33)

## G2 — ширина таблиц 0 нарушений; у каждой таблицы подпись и одна фраза вывода
CHECK: python3 -m models_v2.gl3v.harj_pril --forma
EXPECT: ok; ширина > 60: 0; таблиц без подписи: 0; таблиц без ровно одной фразы вывода: 0
EVIDENCE: «ok; ширина > 60: 0; таблиц без подписи: 0; таблиц без ровно одной фразы вывода: 0», код 0

## G3 — числа приложения равны источникам (по каждому из восьми файлов)
CHECK: python3 -m models_v2.gl3v.harj_pril --chisla
EXPECT: ok по файлам P_a, P_b, P_v, P_g, P_d, P_e, P_zh, P_z
EVIDENCE: восемь строк «P_<…>.md: ok» (P_a_okна, P_b_bumagi, P_v_goda, P_g_filtr, P_d_ustojchivost, P_e_sravnenie, P_zh_otbor, P_z_irao), код 0; для P_z включён пересчёт справочного счёта (`--spravka --check`: ok)

## G4 — сводка центрирования под решение владельца; D второй клетки 1,428; тексты кругов не изменены
CHECK: python3 -m models_v2.gl3v.harj_centr --itog && python3 -m models_v2.gl3v.harj_centr --period-md && python3 -m models_v2.gl3v.harj_centr --krug 15 --check && python3 -m models_v2.gl3v.harj_centr --krug 16 --check && grep -c "1.429" docs/plany/harj/CENTR/PERIOD_B.md docs/plany/harj/CENTR/ITOG_CENTR.md && git diff --stat docs/plany/harj/CENTR/K1*
EXPECT: --krug 15/16 --check → ok; "1.429" — 0 в обоих файлах; git diff --stat по CENTR/K1* пуст
EVIDENCE: --krug 15 --check: «… совпадают с пересборкой: ok»; --krug 16 --check: «… ok»; PERIOD_B.md:0, ITOG_CENTR.md:0; `git diff --stat docs/plany/harj/CENTR/K1*` — пусто (0 строк); D второй клетки в файлах — 1.428

## G5 — тесты
CHECK: python3 -m pytest tests/test_gl3v_harj_pril_*.py tests/test_gl3v_harj_centr_*.py -q
EXPECT: новые тесты и мутанты проходят; centr_*: без красных, кроме тех, что утверждают прежнюю роль (называются дирижёру)
EVIDENCE: pril_* — 61 passed (forma 15, chisla 26, irao 12, centr 8; мутанты внутри); centr_* — 185 passed, 1 failed: `test_gl3v_harj_centr_bez_vybora.py::test_mean_of_nine_years_equals_base_csv` — тест утверждает прежнюю роль (`VS.base()` = K11.Jl15: сверяет среднее девяти годовых рядов `ITOG2/ryady/HARJ_K11.Jl15_h*.parquet` с числом «базовой» из `PERIOD_CHISLA.csv`, где теперь K14); тест не правился — назван дирижёру. Два других из трёх прежних красных (`test_period_numbers_equal_csv`, `test_itog_centr_has_counters_rule_and_three_versions`) позеленели без правки тестов.

## G6 — счётчики не менялись; охрана дат
CHECK: python3 -m models_v2.gl3v.harj_pril --ohrana ; git diff --stat docs/plany/harj/CENTR/SCHET.json
EXPECT: в SCHET.json 4650 / 4527, diff пуст; дат позже 03.02.2026 в числах приложения нет
EVIDENCE: «ok; счётчики 4650 / 4527; открыто путей 157, запрещённых 0»; diff SCHET.json пуст; справочный счёт: просмотров full 3 + тест 2019 — 3, в реестр отбора 0 (`PRILOZHENIE/SCHET_SPRAVKA.json`)

## G7 — чужие файлы не тронуты
CHECK: git status --short | grep -E "harj_itog2|harj_gl3|harj_okno|ITOG2/|GLAVA3/|OKNO|tests/"
EXPECT: нет моих правок в harj_itog2, harj_gl3, harj_okno*, ITOG2/, GLAVA3/, OKNO*/; в tests/ только новые test_gl3v_harj_pril_*.py
EVIDENCE: в списке изменённых тестов — файлы тестировщика (`test_gl3v_harj_gl3_vyhody`, `_itog2_check`, `_itog2_ryady`, `_itog2_sravn`, `_paket_shirina`, `_paket_versii`; `ITOG2/GATES_T5.md`), они не мои; мои — новые `tests/test_gl3v_harj_pril_{forma,chisla,irao,centr}.py`, `models_v2/gl3v/harj_pril/`, `harj_centr/k7_{versii,itog,period_md}.py`, `CENTR/ITOG_CENTR.md`, `CENTR/PERIOD_B.md`, `PRILOZHENIE/`, `tmp/harj_pril/`, `data/regen/gl3v/HARJ/PRIL/`

## Реестр
закрыто 7 из 7 (G5 — с названным красным тестом прежней роли); ABANDON: 0; pending: 0
