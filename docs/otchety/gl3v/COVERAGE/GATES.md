# GATES — лист Р4-COV (Ж-314, волна 4b, 28.11.2026)

Владелец (дословно): «Не смешивать готовность таблицы и успешность научной гипотезы.» и «Исправить обозначение «совпало» в последней сводке.»

Входы матрицы и главной таблицы читаются с диска; закрытые входы печатаются с sha256, живые (реестр, журнал, `M17_ALL.csv`) — не читаются; новые файлы параллельных листов (`T4/C3`, `T1/S`, `T1/C7`, `U/S`, `T3/C7`) не читаются (класс № 178/215; тест `test_inputs_do_not_include_live_registry_or_new_sheets`).

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 | `python3 -W ignore -m models_v2.gl3v.cov.build --write` | rc 0, записаны 4 файла | «записаны: DISSERTATION_COVERAGE.md, .csv, TSELI_12.md, .csv», rc 0 |
| G2 | `python3 -W ignore -m models_v2.gl3v.cov.build --check` | сверка ок | «сверка ок», rc 0 |
| G3 | `python3 -W ignore -m models_v2.gl3v.cov.build --check-known` | известные ответы | «известный ответ ок: S, 12 ячеек, резерв гибрида не достижение, счётчик 1 = 6» |
| G4 | `svod.build --write`, `--check`, `--check-known` | зелёные; LSTM/GRU «не воспроизведено…», гибрид «резерв = …», LightGBM h5, S | «сверка ок»; «известный ответ ок; мутантов поймано 26 из 26 …» |
| G5 | `pytest tests/test_gl3v_cov_cells.py tests/test_gl3v_svod_povtor.py tests/test_gl3v_zapusk_zam.py tests/test_gl3v_zapusk.py` и старые тесты сводки | все прошли | cov+zapusk: 30 passed; svod_povtor: 9 passed; старые svod_fixstatus, svod_k3, m17_steps_svod, r4t_svod_fig: прошли (прогон 246 с: 40 passed вместе с povtor) |
| G6 | `python3 -W ignore -m models_v2.gl3v.common.zapusk --check` | OK | «OK» |
| G7 | мутант «sha без файла замыкания» | пойман | `test_mutant_sha_without_closure_file_is_caught` passed |
| G8 | восемь счётчиков и число готовых таблиц/рисунков/слайдов | в `TSELI_12.md` | 6/12; 0/12; 0/21; 0/9; 0/3; 0/9 таблиц; 0/9 рисунков; 1/10 слайдов |

Отступление: столбец S вынесен в отдельную таблицу «Превышение цели S» сводки (старые тесты `test_columns_follow_zh313_p14_order` и `test_gl3v_svod_k3` фиксируют индексы и последний столбец общей таблицы).
