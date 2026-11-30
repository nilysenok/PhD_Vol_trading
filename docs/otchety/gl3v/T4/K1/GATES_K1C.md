# GATES_K1C — лист Р8b-K1 (кодер): ступень S-K1

↺ Файл гейтов записан после первых модулей (events…io), до регистрации и счёта; порядок «гейты до кода» нарушен, раскрыто в отчёте.

| id | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Строгий набор: на dev 171 → 164, ровно 7 исключений; VTBR 2018-06-04 DPS 17,27 | `python3 -W ignore -m pytest -q tests/test_gl3v_t4k1_events.py` | passed | 8 passed (02:3x) |
| G2 | Слой: известный ответ, вложение побитно, PIT, цена дня d, контроли без `np.roll` | `pytest -q tests/test_gl3v_t4k1_layer.py` | passed | 9 passed |
| G3 | ≥ 100 строк гэпа на каждом h (118 / 118 / 117), вложение 0, K1v h5, h22 = MECH, контроли хуже K1, отказ при < 100 | `pytest -q tests/test_gl3v_t4k1_run.py` | passed | 7 passed |
| G4 | Регистрация до счёта (33 пары dev), отказы до записи, N по своим строкам, неизвестный флаг | `pytest -q tests/test_gl3v_t4k1_reg.py` | passed | 9 passed |
| G5 | Мутанты карточки № 2, 3, 4, 8 | `pytest -q tests/test_gl3v_t4k1_mut.py` | passed | 4 passed |
| G6 | `--check` ничего не пишет, ловит подмену числа, не зависит от строк чужих циклов | `pytest -q tests/test_gl3v_t4k1_rep.py` | passed | 8 passed |
| G7 | Отчёты совпадают с пересборкой | `python3 -W ignore -m models_v2.gl3v.t4k1.rep --check` | rc 0 | rc 0, «отчёты совпадают с пересборкой» |
| G8 | Регистрация раньше рядов | время регистрации реестра 02:38:24 < mtime рядов | да | да (ряды dev записаны после 02:38) |
| G9 | K1v h1 = MECH | — | ABANDON: G9 h1 — MECH считан на HG (R10), база h1 теперь HGT; h5, h22 сверены в G3 | — |
