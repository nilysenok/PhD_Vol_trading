# GATES — движок центрирования `harj_centr` (задание К2, блок 8, круг 1)

Записано до кода, 06.12.2026 по `date` машины; EVIDENCE — после прогона, там же. Новых клеток не считалось: только синтетика и воспроизведение K11.Jl15 (клетка по умолчанию). `--krug 12 --reg` и `--krug 12 --all` не запускались.
Мутанты ставятся в копии модуля внутри теста (`load_mutant`: ровно одно вхождение заменяемого фрагмента, иначе тест падает), файлы проекта не меняются. Таблица «мутант → тест» — внизу.

## G1 — клетка по умолчанию даёт ряды K11.Jl15 побитно
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_centr_default.py`
EXPECT: прошли; sha256 шести файлов `ITOG2/ryady/HARJ_K11.Jl15_h*.parquet` и `..._T2019_h*.parquet` равны константам в тесте (взяты из `ITOG2/ryady/README.md`), все столбцы рядов `POD/K11` побитно.
EVIDENCE: `10 passed in 7.88s` (06.12). Шесть констант sha — в тесте; шаг контроля (9 побитных сверок с `POD/K11`) — там же и в `test_gl3v_harj_centr_schet.py`.

## G2 — тесты T1–T11, каждый мутант падает
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_centr_*.py`
EXPECT: все прошли; каждый мутант из таблицы ниже роняет свою проверку.
EVIDENCE: `138 passed in 52.69s` (14 файлов тестов). 43 теста-мутанта (таблица ниже) — каждый проходит только если мутант роняет проверку (`killed_assert` требует AssertionError именно от проверки).

## G3 — движок и общие модули не тронуты, прежние круги целы
CHECK: `python3 -m models_v2.gl3v.harj_pod.pd_komanda --krug 11 --check`; `git diff --quiet -- models_v2/gl3v/harj_pod models_v2/gl3v/harj_k3 models_v2/gl3v/harj_h1 models_v2/gl3v/common; echo $?`
EXPECT: `ok`; код 0.
EVIDENCE: `HARJ POD K11: карточка, регистрация, контроль, числа, ряды, выбор и тексты совпадают с пересборкой: ok` (код 0); `git diff --quiet …` → код 0.

## G4 — развёртка сетки
CHECK: пример — `python3 -m pytest -q tests/test_gl3v_harj_centr_setka.py` (копия `tmp/harj_centr_k/SETKA_primer.json` во временный каталог круга, команда `--krug 12 --kletki` через `ct_komanda.main`); настоящая — `python3 -m models_v2.gl3v.harj_centr --krug 12 --kletki`.
EXPECT: пример — 17 клеток (плоскость S: 2 степени × 7 наборов лагов = 14; плоскость W: 1 × 1 × 2 окна × 2 k_up = 4; одна общая); настоящая — 244 (210 плоскость S + 35 плоскость W − 1 общая).
EVIDENCE: пример — `6 passed` в `test_gl3v_harj_centr_setka.py` (17 клеток, повтор побайтно тот же файл); настоящая — `круг 12: клеток 244 → …/CENTR/K12/KLETKI.csv`, повтор тот же файл, тест `test_real_k12_has_244_cells` прошёл.

## G5 — счётчики
CHECK: `shasum -a 256 docs/plany/harj/POD/SCHET.json`; `head -12 docs/plany/harj/CENTR/SCHET.json`.
EXPECT: sha `0e6b66dcbe2ee88982d65feeef8f82aab2982f731dfd8ab11e53ec94107e2905`; `CENTR/SCHET.json` начинается с full 330, тест 2019 207 актов (204 уникальных пары).
EVIDENCE: sha `0e6b66dcbe2ee88982d65feeef8f82aab2982f731dfd8ab11e53ec94107e2905`; `CENTR/SCHET.json`: nachalo full 330, t2019 207, pary_t2019_unikalnyh 204; krugi {}; itogo 330 / 207 / 0 / 204.

## G6 — замер времени
CHECK: `OMP_NUM_THREADS=2 PYTHONPATH=. python3 tmp/harj_centr_k/zamer.py` (клетка K11.Jl15: dev + full + тест 2019 на трёх горизонтах, без записи в реестр; для верхней оценки — клетка с шестью лагами и окном 78).
EXPECT: время клетки, оценка круга на 250 клеток.
EVIDENCE: K11.Jl15: 0,98 с (dev 0,33 + full 0,48 + тест 0,17); сложная (лаги 1-2-3-5-10-22, окно 78): 1,05 с; загрузка панелей 0,2 с. Оценка 244 клеток: движок ≈ 4–5 мин; с метриками, реестром, записью рядов (D ≤ 3 %) и выходами — ≈ 6–10 мин (потолок: накладные расходы реестра и выходов на настоящей панели не измерялись, чтобы не считать клетки круга 12).

## G7 — новых клеток не посчитано
CHECK: `ls data/regen/gl3v/HARJ/CENTR/`; `test ! -e docs/plany/harj/CENTR/REESTR.csv`; `git status --short docs/plany/harj/CENTR`.
EXPECT: в `data/regen/gl3v/HARJ/CENTR/` только ряды воспроизведения базовой или каталога нет; реестра круга 12 нет.
EVIDENCE: `ls: data/regen/gl3v/HARJ/CENTR: No such file or directory` (каталога нет: ряды базовой уже лежат у POD, воспроизведение сверялось в памяти); `REESTR.csv` нет; новые файлы CENTR: `DVIZHOK.md`, `GATES_DVIZHOK.md`, `SCHET.json`, `K12/KLETKI.csv` (не закоммичен — это делает дирижёр до `--reg`).

## Мутант → тест
| Мутант | Тест |
|---|---|
| окно 67 вместо 66; степень 0,6251; лаги с 22 | `default`: `test_mutant_default_*` |
| сдвиг лага k+1; без J_t; порог ×1,01 | `default`: `test_mutants_in_engine_break_sha[lag6, nojt, thr]` |
| порог фильтра: по нижней границе; без `k_up`; `k_up` не в признаке `up` | `filtr`: `test_mutants_of_filter_are_caught[kmin, nok]`, `test_mutant_k_not_in_up_flag_is_caught` |
| лаг «вперёд» (−k); лаг через границу бумаг; лаг k+1; окно дефектных дней всегда 22 | `lagi`: четыре `test_mutant_*` |
| длина окна +1 мес.; месяцы нацело в годы; граница обучения сдвинута на 3 мес. | `okno`: `test_mutants_window_length_caught[plus1, years]`, `test_mutant_boundary_shifted_forward_caught` |
| ключ памяти без полей клетки; `params_sha` без окна, лагов или `k_up` | `klyuch`: `test_mutant_memo_key_without_fields_is_caught`, `test_mutant_params_sha_without_field_is_caught[nowin, nolag, nok]` |
| охрана панели снята; предел даты +1 день; охрана путей снята | `ohrana`: три `test_mutant_*` |
| счётный модуль выпал из `code_sha`; файл движка выпал; стоп по коду снят | `kod`: три `test_mutant_*` |
| проверка git карточки снята | `reg`: `test_mutant_git_check_removed_is_caught` |
| число без регистрации пары; дубль результата; итог без начала; `--check` не сверяет `SCHET.json` | `schet`: `test_mutant_view_without_registration_check`, `test_mutants_of_counters_caught[dup, nostart, nocheck]` |
| граница планки не включается; D_Б не учитывается; планка 1 по порогу 2 %; знак отклонения потерян; чтение Б по дате прогноза; чтение Б строго «раньше» | `planki`: `test_mutants_of_bands_caught[excl, nodb, b15]`, `test_mutant_sign_lost_caught`, `test_mutants_of_reading_b_caught[bydate, strict]` |
| шаг степени 0,025; шаг окна 6; ось `k_up` без значений выше 1,0; без удаления лага; граница ±2 % не включается | `sosedi`: пять `test_mutant_*` |
| период без 2026; контроль записанного снят; январь–февраль за все годы | `period`: три `test_mutant_*` |
