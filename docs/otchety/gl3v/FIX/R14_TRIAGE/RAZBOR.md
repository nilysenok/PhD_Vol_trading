# Разбор остановленной полной проверки R14 (Ж-334), 02.12.2026

Источник: логи `full_r14_logs/pytest_{1..4}.log` (запуск `zsh scripts/gl3v_check.sh`, 11:51, прерван дирижёром ~11:58).
Имена восстановлены сбором тех же частей (`pytest --collect-only`, тот же порядок файлов `tests/test_gl3v_*.py`, круговое разбиение на 4):
число тестов частей 1716 / 1535 / 1610 / 1612 сходится с процентами в логах; отметки `s`/`x` в логах совпадают с ожидаемыми тестами
(например, `x` части 4 № 222 — латентный xfail `test_gl3v_m7_sha_iso.py::test_new_close_module_does_not_change_code_sha`, № 217 а).

| Часть | Позиция | Тест | Результат | Причина |
|---|---|---|---|---|
| 1 | 356 | `tests/test_gl3v_r13k_harj.py::test_h22_untouched_and_overlay_known_answer` | F | закрепляет R13: ждёт `UPR11.HJ5.C1` как simple/rec h5; в R14 (Ж-332) simple/rec h5 — `UPR11.HJ5.S1`, C1 — extra |
| 3 | 336 | `tests/test_gl3v_r13_otd.py::test_upr11_rows_come_from_series_sources` | F | `KeyError ('UPR11.HJ5.C1','5')` — та же причина |
| 3 | 338 | `tests/test_gl3v_r13_otd.py::test_mutation_upr11_version_not_found_is_refused` | F | мутант снимает C1, которой в R14 нет среди строк — отказа нет; та же причина |
| 2 | 213 | `tests/test_gl3v_m7_nn.py::test_future_features_do_not_change_past_predictions_and_shift_mutation_is_caught` | Fatal Python error (segfault) | № 152: в части 2 lightgbm и xgboost загружены до torch (`import_order_part2.txt`), `m7/nn.py` закрепляет только `set_num_threads(1)` в обучении, без закрепления при импорте и interop |

Перезапуск трёх тестов отдельно (02.12 13:2x) — 3 failed, те же сообщения.

Воспроизведение № 152 (без правок):
- A: сбор всех файлов части 2 (`files_part2.txt`), исполнение только `-k test_gl3v_m7_nn` — rc 139, «Fatal Python error: Segmentation fault» (`repro_A_part2_imports_m7nn.txt`);
- B: `tests/test_gl3v_m7_nn.py` отдельно — 6 passed, rc 0 (`repro_B_m7nn_alone.txt`);
- C: как A, но в процессе `import lightgbm, xgboost; import models_v2.s14` (записанный обход № 152: torch 1 поток, 1 interop) — 6 passed, rc 0 (`repro_C_with_s14_pin.txt`).

Исправление в `m7/nn.py` недопустимо: файл входит в sha заморозки NN (`m7z/nn_close.py`, `CODE`). Обход — в тестовых файлах, которые доводят до torch (лист Л3).

Не прошли до остановки: часть 1 — 1122 из 1716, часть 2 — 212 из 1535, часть 3 — 774 из 1610, часть 4 — 467 из 1612; `--check` модулей не запускались.
