# GATES — К4: лаги 1…22 и перерегистрация кода `--perekod` (блок 8, круг 2)

Записано до кода, 06.12.2026 17:45 по `date` машины. EVIDENCE — после прогона, там же. Новых клеток не считается: `--reg` и `--all` для новых кругов не запускаются. До правки: процессов `harj_centr --krug` нет (`pgrep -f "harj_centr --krug"` пуст). Хэши до правки — `tmp/harj_centr_k4/SHA_do.txt` (тексты и реестр), `SHA_ryady_do.txt` (888 рядов кругов 12 и 13).

## G1 — перерегистрация кругов 12 и 13
CHECK: `OMP_NUM_THREADS=2 python3 -m models_v2.gl3v.harj_centr --krug 12 --perekod`; то же для `--krug 13` (по одной, в фоне, `tmp/harj_centr_k4/perekod_12.log`, `perekod_13.log`).
EXPECT: «совпало побитно», клеток 244 и 278, рядов 1464 и 1668; код 0; в реестре по одной новой строке `perekod` на круг, остальные строки реестра (3132 reg + 4698 res) без изменений.
EVIDENCE: 06.12 17:53–18:09 (круг 12), 18:03–18:12 (круг 13). `perekod_12.log`: «HARJ CENTR K12: перерегистрация кода: совпало побитно — клеток 244, рядов 1464 … code_sha 6b2d0cfd33a19cfd → 19569df8bd208d6f; запись в реестр; счётчики не изменены»; `perekod_13.log`: то же, клеток 278, рядов 1668. Реестр: 7832 строк = 7831 прежних (побайтно префикс: `cmp` с `git show HEAD:…/REESTR.csv`) + 2 строки `perekod` (`git diff --numstat`: 2 добавлено, 0 удалено); reg 3132, res 4698.

## G2 — `--check` кругов 12 и 13 после перерегистрации
CHECK: `OMP_NUM_THREADS=2 python3 -m models_v2.gl3v.harj_centr --krug 12 --check`; то же для 13 (по одной, в фоне, `check_12.log`, `check_13.log`).
EXPECT: «…совпадают с пересборкой: ok», код 0.
EVIDENCE: `check_12.log` (18:12–18:21) и `check_13.log` (18:21–18:30): «HARJ CENTR K12 [K13]: карточка, регистрация, код, контроль, числа, ряды, счётчики и тексты совпадают с пересборкой: ok». До перерегистрации (в синтетике, `test_check_red_after_code_edit_perekod_accepts_and_counters_stay`) тот же `--check` краснеет: «sha кода не совпадает с регистрацией».

## G3 — тесты, мутанты падают
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_centr_*.py`
EXPECT: все прошли (прежние тесты — без правок); мутанты `perekod` и `lagi22` (таблица внизу) убиты.
EVIDENCE: НЕ ЗАКРЫТ ПОЛНОСТЬЮ: `2 failed, 154 passed in 108.80s` (18:35). Новые файлы `lagi22` (10 тестов) и `perekod` (8) прошли, все мутанты убиты. Два СУЩЕСТВУЮЩИХ теста утверждают старый пул из шести допустимых лагов и по заданию не правятся: `tests/test_gl3v_harj_centr_lagi.py::test_lag_set_validated[bad2]` (набор лагов (4,) обязан отказывать) и `tests/test_gl3v_harj_centr_setka.py::test_subsets_count_and_validation` (плоскость с `lagi_iz: [1, 4]` обязана отказывать). Остальные 154 — зелёные; новое поведение (лаг 4 допустим) проверяют `lagi22::test_allowed_lags_are_1_to_22` и `test_primer_with_lags_4_7_15_expands_without_counting`.

## G4 — счётчики прежние
CHECK: `shasum -a 256 docs/plany/harj/CENTR/SCHET.json`; `python3 tmp/harj_centr_k4/proverka_schet.py`.
EXPECT: sha равен записанному до правки (`SHA_do.txt`); итог full 1896, тест 2019 1773 (круг 12 — 1062 / 939, круг 13 — 1896 / 1773); число строк reg и res в реестре — 3132 и 4698.
EVIDENCE: `proverka_schet.py` (18:31): «SCHET.json: итого full 1896, тест 2019 1773; по кругам: К12: 1062 / 939; К13: 1896 / 1773», «SCHET.json равен выводу из реестра: да», «как до правки …: да»; reg 3132, res 4698, perekod 2. `SCHET.json` в списке `shasum -c` — OK (файл не менялся).

## G5 — тексты и ряды кругов 12 и 13 побайтно прежние
CHECK: `git diff --stat -- docs/plany/harj/CENTR/K12 docs/plany/harj/CENTR/K13`; `cd docs/plany/harj/CENTR && shasum -a 256 -c ../../../../tmp/harj_centr_k4/SHA_do.txt` (кроме `REESTR.csv` — в нём только добавленные строки `perekod`); сверка 888 рядов в `data/regen/gl3v/HARJ/CENTR/` с `SHA_ryady_do.txt`.
EXPECT: `git diff --stat` пуст; все файлы кругов — OK; ряды — OK; `REESTR.csv`: старые строки — побайтно префикс нового файла.
EVIDENCE: `git diff --stat -- …/K12 …/K13 …/SCHET.json` — пусто; `shasum -a 256 -c` по 25 файлам (24 файла кругов + `SCHET.json`) — 25 OK, не-OK 0; 888 рядов в `data/regen/gl3v/HARJ/CENTR/K12, K13` — 888 OK, не-OK 0; `REESTR.csv` — префикс (см. G1).

## G6 — развёртка примера с лагами 4, 7, 15 (без счёта)
CHECK: `python3 tmp/harj_centr_k4/razvertka_primer.py` (читает `tmp/harj_centr_k4/SETKA_primer.json`, печатает id клеток; реестр и данные не открывает); `python3 -m pytest -q tests/test_gl3v_harj_centr_lagi22.py -k primer`.
EXPECT: клетки с лагами 4, 7, 15 и именами вида `K12.L6250.J4-7-15.W66.U100`; число клеток равно ожидаемому в тесте; REESTR.csv не меняется.
EVIDENCE: `razvertka_primer.py`: «клеток 11 … ожидаемые клетки: да» (J0, J4, J7, J15, J4-7, J4-15, J7-15, J4-7-15 при W66.U100 + три клетки плоскости W: W60.U100, W60.U105, W66.U105); `pytest … -k primer` — 1 passed (тест сверяет и побайтную неизменность реестра).

## G7 — новых клеток не посчитано
CHECK: `python3 tmp/harj_centr_k4/proverka_schet.py` (строки реестра по видам и кругам); `ls docs/plany/harj/CENTR | grep -E "^K[0-9]+$"`.
EXPECT: круги реестра — только 12 и 13; reg 3132, res 4698 — как до правки; каталоги кругов — K12, K13.
EVIDENCE: `proverka_schet.py`: круги реестра 12 и 13 (reg 1464 / 1668, res 2196 / 2502, perekod по 1); reg 3132 и res 4698 — как до правки. Каталоги кругов в `CENTR/`: только K12, K13 (`ls docs/plany/harj/CENTR | grep -E "^K[0-9]+$"`).

## Мутант → тест
| Мутант | Тест |
|---|---|
| пул допустимых лагов — прежние шесть; лаг 22 запрещён; лаг 0 разрешён; нецелый лаг принят | `lagi22`: `test_mutants_of_allowed_lags_caught` |
| пул соседей = пул допустимых; удаление только из пула; пул без лага 22 | `lagi22`: `test_mutants_of_neighbor_pool_caught` |
| перерегистрация без сверки (`bad = []`) принимает правку, меняющую ряд одной клетки | `perekod`: `test_perekod_mutant_without_comparison_is_caught` |
| `--check` принимает любой `code_sha`; принятие не зависит от `probe` и перерегистрации | `perekod`: `test_mutants_of_code_acceptance_in_check` |
| принятие не привязано к кругу, к виду строки или к признаку «совпало побитно» | `perekod`: `test_accept_rules_and_mutants` |
| запись перерегистрации записана как регистрация (счётчики растут) | `perekod`: `test_perekod_record_is_not_a_registration_or_result` |
| правка, меняющая один ряд, — отказ без записи в реестр, код 1 | `perekod`: `test_perekod_refuses_when_one_series_changes` |
