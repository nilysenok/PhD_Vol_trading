# GATES — блок 8, круг 2, раздел К5: пакет базовой K11.Jl15 (два периода, ширина, правки текстов, версия как параметр)

Задание: `docs/zadaniya/2026-12-06_harj_blok8_krug2_paket.md`, раздел К5. Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`, `OMP_NUM_THREADS=2`. Записано до работы (06.12.2026, 18:55 по `date`); EVIDENCE снят 06.12.2026 19:2x после последней правки кода и пересборки.

## G1 — sha256 24 файлов рядов и потерь базовой прежние
CHECK: до правки — `tmp/harj_paket_k5/sha_do.txt` (24 строки `shasum -a 256` по `HARJ_K11.Jl15_h*`, `_T2019_h*`, `_POTERI_*`); после — `cd docs/plany/harj/ITOG2/ryady && shasum -a 256 -c ../../../../../tmp/harj_paket_k5/sha_do.txt | grep -c ': OK'`
EXPECT: 24
EVIDENCE: 24 (вывод команды); `README.md` в `ryady/` пересобран (sha — список «файл — sha256» в блоке кода).

## G2 — `--check` трёх пакетов
CHECK: `python3 -m models_v2.gl3v.harj_itog2.i2_komanda --check`; `python3 -m models_v2.gl3v.harj_gl3.g3_komanda --check`; `python3 -m models_v2.gl3v.harj_okno --check`
EXPECT: `check: ок` / `check: ок` / `ok`, коды 0; проверка покрывает новые файлы и таблицы обоих периодов (тесты подмены в `tests/test_gl3v_harj_itog2_period.py`, `..._gl3_period.py`)
EVIDENCE: `check: ок` код 0; `check: ок` код 0; `HARJ OKNO: ряды, таблицы, OKNO.md, SCHET_OKNO.json, контроль K11.Jl15 совпадают с пересборкой: ok` (G2 побитно 6 из 6; G5 запрещённых 0; G7 sha POD/SCHET.json как на момент счёта). `i2_vyhody.build` включает `PERIOD_*.csv` и контроль якоря 2026 (`KONTROL.json`, ключ «якорь_2026») — `check` сверяет их с пересборкой.

## G3 — шесть чисел базовой в периоде до 03.02.2026 и строка января–февраля 2026
CHECK: `python3 tmp/harj_paket_k5/g3_period.py`
EXPECT: full до 03.02.2026 0,489608 / 0,723926 / 0,881634 (до 1e-6 к OKNO_M17); тест 2019 0,300500 / 0,406838 / 0,464379; строка янв–фев 2026 — 442 / 374 / 85 строк, М17 0,595456 / 0,587184 / 0,711525; среднее по годам — девять лет
EVIDENCE: «G3: ок»; янв–фев 2026: дат 26 / 22 / 5, строк 442 / 374 / 85, замен 9 / 0 / 1, М17 0.595456 / 0.587184 / 0.711525 (равны OKNO_M17); среднее по годам (девять лет) 0.490144 / 0.748514 / 0.913460; D до 2025 1.999964 % (планка 0), до 03.02.2026 2.172224 % (планки нет), среднее по годам 2.113292 % (нет), чтение Б 1.924184 % (планка 0).

## G4 — ширина таблиц не больше 60 знаков
CHECK: `python3 tmp/harj_paket_k5/shirina.py`
EXPECT: таблиц шире 60 — 0 во всех четырёх файлах
EVIDENCE: ITOG.md — 942 строки таблиц, наибольшая 60, шире 60: 0; GLAVA3.md — 322, 55, 0; ryady/README.md — таблиц нет (списки), 0; OKNO.md — 255, 56, 0. Код 0. Тот же контроль — `tests/test_gl3v_harj_paket_shirina.py` (знаки, не байты).

## G5 — тесты
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_itog2_*.py tests/test_gl3v_harj_gl3_*.py tests/test_gl3v_harj_okno_*.py tests/test_gl3v_harj_paket_shirina.py`; мутанты — `python3 tmp/harj_paket_k5/mutanty.py`
EXPECT: все прошли (или названы существующие тесты, утверждающие прежний текст, — не правятся); мутанты падают: 2026 год в «среднем по годам»; строка с датой цели после 03.02.2026 в периоде; год по дате цели; ширина 61 знак; пример README с NameError; параметр версии с неверным id
EVIDENCE: 177 прошли, 5 упали — все пять существующие тесты, утверждающие прежний вид (не правятся, названы в отчёте): `test_gl3v_harj_itog2_poteri.py::test_sha256_equal_readme`, `test_gl3v_harj_itog2_ryady_t2019.py::test_readme_sha_equal_files`, `test_gl3v_harj_itog2_ryady.py::test_readme_sha_equal_files_and_names_present` (ждут sha в таблице README; по заданию — список в блоке кода), `test_gl3v_harj_okno_metriki.py::test_periods_years_and_2026_row_known_answer` (среднее годовых периода Б по 10 годам; по заданию — девять), `::test_replacement_share_excludes_rv_nonpositive_rows` (доля замен по строкам rv > 0; по заданию — по всем строкам ряда). `mutanty.py`: шесть мутантов, все пойманы («все мутанты пойманы»); пример README без `a` — NameError внутри `test_readme_example_d_series_runs…`; неверный id версии — FileNotFoundError в `test_version_parameter_catches_changed_forecast_and_names_by_version`.

## G6 — разбор текстов: каждый пункт `RAZBOR_TEKSTOV.md` разделов 1–2 (кроме K12/K13 — «не здесь», круг 3)
CHECK: таблица «пункт — исправлено: файл, место / не исправлено: причина» в отчёте; `grep` по сгенерированным файлам: «коридор ±5», «планка 3-я», «значения с датами 2026», «данные 2026 и позже», «Данные 2020 и позже», «правило `diss`» без пояснения
EXPECT: по каждому из пунктов 1–29 (кроме 10, 11, 18 — K12/K13 REZULTAT/VYBOR) строка; устаревших фраз в `ITOG2/`, `GLAVA3/`, `OKNO/OKNO.md`, `ITOG/DLYA_POTREBITELEJ.md` нет
EVIDENCE: grep по `ITOG2/ITOG.md`, `ITOG2/ryady/README.md`, `GLAVA3/GLAVA3.md`, `OKNO/OKNO.md`, `ITOG/DLYA_POTREBITELEJ.md` на шаблоны «коридор ±5», «планка 3», «не печатаются», «2026 и позже», «2020 и позже», «k11.jl15» — 0 совпадений; «правило `diss`» в словаре ITOG.md с пояснением. Совпадения в `ITOG2/GATES.md` — прежний лист круга, не правится. Таблица по пунктам — в отчёте.

## G7 — версия как параметр
CHECK: `python3 tmp/harj_paket_k5/proba_versiya.py`
EXPECT: шесть чисел в двух чтениях и двух периодах, таблицы по бумагам, по годам, доли замен, без года и без бумаги, ряды прогнозов и потери — совпадают с базовой (ряды и потери побайтно)
EVIDENCE: `PERIOD_CHISLA/D/GODA/FILTR/USTOJCH.csv` — байты равны выходам базовой; ряды и потери: различий 0; «ИТОГ: ок». Те же сверки — в `tests/test_gl3v_harj_paket_shirina.py` (ITOG2 и GLAVA3, T3_2 по копии равна базовой).

## G8 — `git status`: нет моих правок вне владения
CHECK: `git status --short | grep -E 'harj_centr|docs/plany/harj/CENTR|harj_pod|harj_k3|harj_h1/calc|/common/'`
EXPECT: только изменения `CENTR/REESTR.csv`, `CENTR/SCHET.json` от счёта круга 14 (не мои); моих правок в этих путях нет
EVIDENCE: в списке `CENTR/REESTR.csv`, `CENTR/SCHET.json` (M) и `CENTR/K14/*` (новые) — от счёта круга 14; `harj_centr`, `harj_pod`, `harj_k3`, `harj_h1/calc`, `common/` — нет.
