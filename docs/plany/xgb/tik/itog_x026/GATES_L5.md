# GATES_L5 — лист ИТ-Л5 (манифест хэшей, тесты форм, пять старых красных тестов), 08.12.2026

Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, `OMP_NUM_THREADS=1`.
Версия — из `krug_11/VYBOR_K11.csv`. До работы: sha256 `POPYTKI.csv` 7356b920ef31b5f2…, `PROSMOTRY.csv` d816c2d08b5bb74e….
Гейты записаны до первой правки кода; EVIDENCE заполнен после выполнения (08.12).

| № | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | манифест записан: файлы версии, рядов опоры, матрицы, ryady_x026, period2 | `python3 -m models_v2.gl3v.xgbtik.st41_manifest --write` | код 0, «записано N файлов» | «записано 21919 файлов, 258409882 байт» |
| G2 | сверка манифеста с диском | `python3 -m models_v2.gl3v.xgbtik.st41_manifest --check` | код 0, «совпали N файлов» | «совпали 21919 файлов» (после пересборок и после полного прогона) |
| G3 | подмена байта / лишний / недостающий файл — отказ с перечнем; `--check` ничего не пишет | `pytest tests/test_gl3v_xgbtik_st41_manifest.py` | все passed | 8 passed |
| G4 | формы T2a, T2v на ступенях круга 11; три мутанта пойманы новым тестом | `pytest tests/test_gl3v_xgbtik_st41_formy.py` | все passed | 7 passed (4 мутанта: T2a без дисперсии, T2v без дисперсии, окно +1 якорь, окно по верхнему году) |
| G5 | `test_real_versions_are_those_of_the_round` | pytest на тест | passed | passed после правки теста (ZHURNAL_L5, п. 3, № 1) |
| G6 | `test_chapter_3_files_match_a_fresh_build` | pytest на тест | passed | passed после `st23_gl3 --write`, тест не менялся |
| G7 | `test_sravnenie_matches_otchet_krug_7` | pytest на тест | passed | passed после `sravn_run --write`, тест не менялся |
| G8 | `test_shrink_cells_equal_source_cells_independently` | pytest на тест | passed | passed после правки теста (№ 4) |
| G9 | `test_check_writes_nothing_and_files_are_in_tabl_dir` | pytest на тест | passed | passed после `st24_opora --write`, `tabl_run --write`, тест не менялся |
| G10 | попытки не открывались | `shasum -a 256 docs/plany/xgb/tik/POPYTKI.csv docs/plany/xgb/tik/PROSMOTRY.csv` | 7356b920ef31b5f2… и d816c2d08b5bb74e… | 7356b920ef31b5f253ef…, d816c2d08b5bb74e6709…; `POPYTKI.csv` 1877 строк = заголовок + 1876 попыток |
| G11 | полный прогон пакета | `python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py)` | красных нет | 1801 passed, 0 failed (`pytest_L5.txt`); до работы — 5 failed, 1781 passed |
| G12 | размер файлов, компиляция | `wc -l`, `python3 -m py_compile` | ≤ 500 строк; код 0 | st41_manifest.py 156; тесты 172 и 133; компиляция без ошибок |

Закрыто 12 из 12; ABANDON нет.
