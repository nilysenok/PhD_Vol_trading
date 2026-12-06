# GATES Ц5а — честность ворот, выходные, двойники, кандидаты, лучшая пара (kodir, 06.12.2026, 17:46–18:08)

Лист: `docs/plany/diap/zadaniya/C5a_chestnost_vorota.md`. Режим данных — только `razrabotka` (≤ 30.12.2021); `zagruzit("proverka")` на настоящих файлах и `c.py --vorota` не вызывались.

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 тесты | `python3 -m pytest tests/diap -q -k test_c_` | 0 failed | `543 passed, 1088 deselected in 51.87s` (18:07; в том числе 72 теста соседа Ц5б) |
| G2 пять путей обхода | `python3 -m pytest tests/diap/test_c_obhod.py -q` | каждый путь — отказ | `8 passed`: `obhod_1` chitat_bary, `obhod_2` chitat_imoex, `obhod_3` sobrat_rynok(proverka), `obhod_4` чужой замок при настоящих путях (+ stavka диссертации), `obhod_5` `_SOST` вручную; шестой — `test_c_vorota.py::test_chuzhoj_katalog_cel_pri_nastoyashchih_putyah_otkaz` (otkryt) |
| G3 `--dvojniki`, `--kandidaty` на настоящем реестре | `c.py --kandidaty C7r`; `c.py.main(["--dvojniki","C7","C7d"], papka_kart=<scratchpad>)` | таблицы | таблицы в `C5a_OTCHET.md`; `--kandidaty C7r` код 0; двойники — 11 допущенных строк C7, карточка записана в scratchpad (в `kartochki/` ничего не писалось) |
| G4 `--check` | `python3 scripts/diap/c.py --check` | код 0, пересчитано > 0 | `реестр: пересчитано и сверено 116, только печать (прежний sha_koda) 116`; `печать и последний коммит: прежние 117 строк … начало текущих (новых: 116)`; код 0 |
| G5 мутации п. 1, 2, 3, 4, 5, 6, 7 | `scratchpad/mut5a.py` (копия, подложенная ошибка → `pytest`) | все пойманы | 38 из 38 поймано (первый прогон 37 + `6.4` после снятия устаревшего `.pyc`); список — в `C5a_OTCHET.md` |
| G6 размеры | `wc -l`; длина функций по `ast` | файл ≤ 500, функция ≤ 60 | максимум файла 392 (`c_dannye.py`), тесты 430 (`test_c_dannye.py`); функций длиннее 40 строк в изменённых файлах нет |
| G7 период проверки не читался | `ls docs/plany/diap/cel/` | нет `vorota.csv`, `vorota_zamok.csv` | `prosmotry_c8_S5.csv prosmotry_c8_S6.csv reestr.csv reestr_pechat.csv` |
