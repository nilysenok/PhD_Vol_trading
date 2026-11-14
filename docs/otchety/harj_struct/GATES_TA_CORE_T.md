# GATES_TA_CORE_T — гейты тестировщика листа TA-CORE (14.11.2026; `S_TA_SPEC.md` разд. 2–4, 8, 10; `GATES_TA.md` C.G1–C.G5)

Тесты: `tests/test_s18_ta_core_{h,nest,known,inputs,pit,cli}.py`. Мутанты — загрузчик `<sp>/loader.py` (исходник боевого `ta_core.py` с одной подменой, `TA_MUT=<id>`, `TA_CORE_PATH=<sp>/loader.py`), `<sp>/test_m14.py`; `<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/ta_mut_core`.
Тесты не пишут в `data/`, `docs/`, реестр, CHECKPOINT. Реальная RV — только в тестах вложения TA1/TA при a := 1.

## T1 — все тесты на коде автора
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_core_nest.py tests/test_s18_ta_core_known.py tests/test_s18_ta_core_inputs.py tests/test_s18_ta_core_pit.py tests/test_s18_ta_core_cli.py -q
EXPECT: все прошли
EVIDENCE: `python3 -m pytest tests/test_s18_ta_core*.py -q` → 106 passed in 99.95s (после сужения снимка, 14.11). Снимок `H.snapshot` теперь узкий: весь `data/regen/harj_struct/TA/`, `CHECKPOINT.json`, `ALL_TRIALS.csv`, `S_TA_*`, `rck.parquet`, `act.parquet`, x1 (2 файла), `w5g.parquet` [+ `TA_WATCH_EXTRA`]; хэш содержимого + mtime_ns + размер; создание файла меняет снимок (параллельные агенты в `harj_struct` больше не мешают). Детектор: `test_snapshot_detector_sees_write_create_and_mtime_touch` (запись в TA/, перезапись CHECKPOINT с тем же содержимым — только mtime, создание ALL_TRIALS).

## T2…T17 — мутации (на мутанте тест падает)
CHECK: TA_CORE_PATH=<sp>/loader.py TA_MUT=<id> python3 -W ignore -m pytest tests/test_s18_ta_core_nest.py tests/test_s18_ta_core_known.py tests/test_s18_ta_core_inputs.py tests/test_s18_ta_core_pit.py -q
EXPECT: failed > 0 для каждого id

| гейт | мутация | id | EVIDENCE (вывод) | ловит |
|---|---|---|---|---|
| T2 | TA-M1 пара входит в день j («закрыто + 1») | m1 | 59 failed, 35 passed | pit (все виды), nest, known |
| T3 | TA-M2 a сессии после t⁺ | m2 | 14 failed, 80 passed | pit[TA, TAP…], known[TA] |
| T4 | TA-M3 a / среднее по D_M (через `inputs`) | m3 | 7 failed, 87 passed | pit: порча act.parquet → `inputs` → `series`; inputs |
| T5 | TA-M4 без ветки a = 1 | m4 | 4 failed, 90 passed | nest (rck, de_e1_state.run, TAC) |
| T6 | TA-M5 np.roll +252 / −252 в a^P | m5a, m5b | 6 failed, 88 passed (оба) | inputs (ash = a_shift, AST), pit (файл act) |
| T7 | TA-M6 вызов `fit_month` | m6a | 16 failed, 73 errors | inputs[бомба, AST], все series |
| T8 | TA-M6 C или M ≠ rck / x1 | m6b, m6c | 3 failed, 91 passed (оба) | nest (rck побитно), inputs |
| T9 | TA-M10 проверка пишет файл | m10 (`TA_WATCH_EXTRA=<sp>`) | 1 failed, 11 deselected (cli, `--check-known`; после сужения снимка, мутант пишет в наблюдаемый `TA_WATCH_EXTRA`) | cli: независимый снимок |
| T10 | TA-M11 ā по всем / не закрытым парам | m11a, m11b | 15 failed, 79 passed (оба) | known[TAC, abar], pit[TAC] |
| T11 | TA-M12 b по всем парам / парам t⁺ > D | m12a, m12b | 7 / 6 failed | known[TAX], pit[TAX] |
| T12 | TA-M14 CLI-проверка минует `ta_core.series` | `<sp>/test_m14.py` | 1 failed: `assert 0 != 0` (rc = 0 при испорченном series) | cli[spoiled series] |
| T13 | TA-M16 ряд получает чужие часы (TA←ash, TAP←a, TAC←ash) | m16a, m16b, m16c | 7 / 3 / 5 failed | nest, known, inputs |

## Замечания (не мутации)
- API `ta_core.series/inputs` согласован со спецификацией; отличие: `inputs(rv=True)` читает реальную RV, `inputs(None)` — нет (в спецификации «rv=None — без RV, иначе реальная»); `ta_core.main` нет — CLI в `ta_core_chk.main(argv, mod=None)`. Тесты написаны по фактическому API.
- S-TAX при b ≡ 0: на полной сетке при ln a ≡ 0 b может быть ≠ 0 из-за округления σ(logit π) (потери равны в пределах 1e-16); побитное вложение проверяется на сетке (0,) — `T.BGRID` (так же делает `ta_core_chk`). Это моя ошибка предположения в первом наброске теста (b ≡ 0 «по ничьей»), исправлена.
- Ограничение: CLI-снимок самого `ta_core_chk.state()` смотрит ограниченный набор файлов; независимый снимок теста — шире (данные и отчёты harj_struct, harj_x1).

Закрыто 13 из 13 (T1–T13).
