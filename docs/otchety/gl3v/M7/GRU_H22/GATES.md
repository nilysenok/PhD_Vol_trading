# GATES — лист Р5-GRU (почему GRU сильна на h22), 28.11.2026

Только чтение сохранённых рядов; архивные модели, ряды и манифесты не меняются. Окна: dev — строго t⁺ ≤ 31.12.2021; full — годы даты 2017–2025 (как М17 full), справочно, «просмотр» (толкования (60), (71)). Данные с датой ≥ 2026 не читаются (кадры обрезаны по году даты ≤ 2025 при загрузке).

| id | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Известный ответ разложения: Q = уровень + наклон + остаток точно на синтетике | `python3 -m pytest -q tests/test_gl3v_gru22_known.py` | passed | 20 passed вместе с G2, G4 (`pytest` трёх файлов, 2,6 с); known — 9 тестов |
| G2 | Мутант «будущее окно в смещении» ловится | `python3 -m pytest -q tests/test_gl3v_gru22_mut.py` | passed | passed: `test_mutant_future_window_in_bias_is_caught` (расхождение > 1e-3 при честном 0), `test_mutant_kl1_pool_with_future_is_caught_and_honest_is_exact` |
| G3 | Пересчёт М17 GRU/LSTM/HAR-J/XGB/LGB без калибровки и GRU/LSTM с КЛ1 совпадает с `KAL/KAL_OSN.csv` (dev, full) до 1e-9 | `python3 -m models_v2.gl3v.gru22.run --check` | rc 0, строка «воспроизведение KAL_OSN» | «воспроизведение KAL_OSN: максимум 2.22e-16 … ПРОВЕРКА ПРОЙДЕНА» |
| G4 | PIT калибровки КЛ1 GRU h22: множитель дня d на кадре, усечённом до t⁺ ≤ d, совпадает побитно с полным (81 дата, 1375 строк); мутант t⁺ ≤ d+31 дн даёт расхождение | `--check` + `tests/test_gl3v_gru22_pit.py` | расхождение 0; мутант ловится | «PIT КЛ1: честный 0.0»; мутант GRU 0,126 (`GRU22_PIT.csv`); `test_real_gru_*` passed |
| G5 | Таблицы разложения по 5 моделям: окно, годы, бумаги, σ-режимы (PIT-терцили) | `python3 -m models_v2.gl3v.gru22.run --write` | CSV в `docs/otchety/gl3v/M7/GRU_H22/` | «записано 14 таблиц, PRICHINY.md»; `GRU22_{DECOMP,YEARS,TICKERS,REGIMES,QUARTERS}.csv` |
| G6 | Вклад калибровки против вклада сети (КЛ1 на всех пяти рядах, raw и КЛ1) | то же | таблица `GRU22_CALIB.csv` | записана; GRU full 1,0236 → 0,7737; HAR-J 0,9137 → 0,7419 |
| G7 | Поведение: гладкость, память, реакция после скачка, 2022 | то же | таблицы `GRU22_BEHAV.csv`, `GRU22_QUARTERS.csv`, `GRU22_TAIL2022.csv` | записаны |
| G8 | `PRICHINY.md` собран из таблиц; ключевые утверждения проверяются кодом (`ClaimFailed`); список переносимых гипотез | `python3 -m models_v2.gl3v.gru22.run --check` | rc 0 | «ПРОВЕРКА ПРОЙДЕНА» (rc 0) |
| G9 | Файлы ≤ 200 строк, `py_compile` | `python3 -m py_compile models_v2/gl3v/gru22/*.py tests/test_gl3v_gru22_*.py`; `wc -l` | rc 0; ≤ 200 | rc 0; максимум 176 строк (`tables.py`); `cargo xtask` к проекту не применяется |
