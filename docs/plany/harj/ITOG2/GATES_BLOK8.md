# GATES — блок 8, круг 1, раздел К3: пакет базовой K11.Jl15 (фильтр, потери, чтение)

Задание: `docs/zadaniya/2026-12-06_harj_blok8_krug1_pravki.md`, раздел К3. Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`, `OMP_NUM_THREADS=2`. Записано до работы (06.12.2026), EVIDENCE — после (16:51 по `date`). Закрыто 6 из 6.

## G1 — sha256 двенадцати файлов рядов прогнозов базовой прежние
CHECK: до правки — `tmp/harj_paket_k/sha_do.txt` (shasum -a 256 по `HARJ_K11.Jl15_h*` и `HARJ_K11.Jl15_T2019_h*`, сверка с `ryady/README.md`); после — `cd docs/plany/harj/ITOG2/ryady && shasum -a 256 -c ../../../../../tmp/harj_paket_k/sha_do.txt`
EXPECT: до правки 12 из 12 равны README; после — 12 строк `OK`
EVIDENCE: до правки 12 из 12 строк README совпали с файлами; после двух `--out` — `shasum -c ... | grep -c ": OK"` = 12, не-OK 0. Сверх того: sha двенадцати файлов потерь при повторной выкладке те же (parquet детерминирован)

## G2 — `i2_komanda --check` покрывает новые файлы и таблицы и проходит
CHECK: `OMP_NUM_THREADS=2 python3 -m models_v2.gl3v.harj_itog2.i2_komanda --check`
EXPECT: `check: ок`, код 0; в проверку входят `FILTR_DOLI.csv`, `CHTENIE.csv` (общий словарь файлов `files`), двенадцать файлов потерь (`i2_poteri.bad_files`), README (с разделом про потери и sha)
EVIDENCE: `check: ок`, код 0. Охват: `tests/test_gl3v_harj_itog2_doli.py::test_bad_files_catches_tampering` — пять подмен в копии файлов потерь (loss в csv, loss по формуле f/rv, `v_m17`, `tp_le_2025`, `v_m17` теста по строкам val2018) и удаление файла — все ловятся с именем файла; чистая копия — без замечаний

## G3 — контроль п. 2: М17 из столбца `loss` равно шести числам базовой (1e-12) и трём числам чтения Б
CHECK: `python3 tmp/harj_paket_k/kontrol_poteri.py`
EXPECT: full 0,488425 / 0,725221 / 0,882000; тест 2019 0,300500 / 0,406838 / 0,464379 (до 1e-12 к `STUPENI.csv`); чтение Б 0,488591 / 0,725761 / 0,884785; ключи потерь = ключи рядов прогнозов; `ok`
EVIDENCE: `G3: ок`, код 0. По 12 файлам с диска (parquet и csv): ключи и значения = ряды, `loss` = `evalq.qlike` (NaN ровно при rv ≤ 0), М17 А из `loss` = STUPENI (1e-12) = `harj_itog.it_metr.m17_of`; Б = 0,488591 / 0,725761 / 0,884785 (до 5e-7); тест 2019 А = Б. Ряд d_t по README (h5 против h1): сумма = М17(b) − М17(a), разность 1,1e-16

## G4 — тесты долей фильтра; мутанты падают; все `itog2`-тесты
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_itog2_doli.py`; `python3 -m pytest -q tests/test_gl3v_harj_itog2_*.py`
EXPECT: прошли; мутанты «знаменатель только rv > 0» и «год по дате цели» падают; во втором запуске падает не более теста состава `ryady/` (13 файлов — правит Т1)
EVIDENCE: `15 passed in 6.52s`; `101 passed, 13 warnings in 50.29s` (ожидание «13 файлов» в `test_gl3v_harj_itog2_ryady.py` к этому моменту уже обновлено Т1 до 25; падений нет). Причины падения мутантов — `python3 tmp/harj_paket_k/mutanty_prichiny.py`: шесть мутантов, каждый на своём утверждении (знаменатель — строка 2025 года 68 против 67; год по цели — 3 замены 2022 года против 2; и т. д.)

## G5 — новые таблицы `ITOG.md` не шире 60 знаков; прежние не тронуты
CHECK: `python3 tmp/harj_paket_k/shirina_novye.py`; `git diff --stat -- 'docs/plany/harj/ITOG2/*.csv'` (прежние csv не изменены)
EXPECT: новые таблицы (доли замен; чтение чисел) — максимум ≤ 60; прежние csv — без изменений (кроме новых файлов)
EVIDENCE: `новых таблиц 3, наибольшая ширина 59 (предел 60): ок` (шесть чисел — 59, «Б − А» — 35, доли замен — 58); `git diff --stat` по csv — пусто; изменены только `ITOG.md` и `ryady/README.md` (прежние таблицы `ITOG.md` не менялись: добавлены разделы)

## G6 — `harj_gl3 --check`
CHECK: `OMP_NUM_THREADS=2 python3 -m models_v2.gl3v.harj_gl3.g3_komanda --check`
EXPECT: ок
EVIDENCE: `check: ок`, код 0
