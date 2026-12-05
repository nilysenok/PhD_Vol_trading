# GATES_L9 — круг 7, лист Л9 (починка обёртки st22_otchet после отказа 05.12 20:04)

Рабочая копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, ветка `gl3-v-xgb`; все команды из корня, `OMP_NUM_THREADS=1`. Боевые `--otkryt`, `--peresobrat`, `--check --krug 7`, числа full и 2019 не запускаются/не читаются.
sha256 до правки и после: `POPYTKI.csv` 8c27f3a92dc1d69d8928180489662829040a192107433bbac8d4be3fc5aae7bf, `PROSMOTRY.csv` ce4920590e275ef22fa6ae3b3252627b2bc34e21ee76be12ccf53677e98ffc8c.

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Дефект 1 воспроизведён: отказ после записи (otkryt / peresobrat / svodka) — красные до правки | `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st22_otkaz.py` на коде до правки | failed | до правки `6 failed in 5.90s` (три теста дефекта 1 среди них) |
| G2 | Дефект 2 воспроизведён: слой с `f_T2v` отвергается — красный до правки | там же | failed | те же 6 (два теста слоя: отказ «остатки Т2в не готовы у [('T19p','T2v')]») |
| G3 | После правки зелёные | та же команда | passed | `7 passed in 8.28s` |
| G4 | M17 dev (T19s, T2v, h22) обёртки = `OCENKA_dev_L2.csv` (1e-9) | `python3 -W ignore scratchpad/dev_t2v.py` | < 1e-9 | 0,533640359307; max Δ 1,1e-16; расхождений 0 (6 ступеней слоя) |
| G5 | Повторный `--otkryt` — просмотры; `--peresobrat` — 0 новых попыток | тест `test_layered_default_forms_include_t2v_and_recorded_pair_rebuilds_without_new_attempts` | passed | входит в G3 |
| G6 | `POPYTKI.csv`, `PROSMOTRY.csv` не изменились | `shasum -a 256` до/после | совпало | совпало (хэши выше) |
| G7 | Все `tests/test_gl3v_xgbtik_*.py` зелёные | `python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py)` | 0 failed | **НЕ закрыт**: `1 failed, 1067 passed in 213.89s`; красный — `test_gl3v_xgbtik_sravn_reestr.py::test_register_all_knows_every_pair_of_popytki_and_vybor` (sravn_data.register_all не знает ступеней круга 7 из боевого POPYTKI.csv; файл вне владения). Страж st14 зелёный |
| G8 | Для `T12_18gp12_d` обёртка открывает h1, h5, h22, вне выбора | тест `test_sverka_irao_opens_h1_and_stays_out_of_the_choice`; `scratchpad/ready_all.py` | passed; hs (1,5,22), 459/459 | passed; hs (1,5,22), ready7 459/459, is_ref True |
| G9 | 242 записанные пары готовы (пересборка не откажет по готовности) | `scratchpad/ready_all.py` | не готовых 0 | не готовых 0 |
