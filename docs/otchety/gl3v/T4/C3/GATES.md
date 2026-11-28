# GATES — лист Р4-H1 (бары M10 2022–2025 и гибрид h1 на full; кодер, автор T4; 28.11.2026)

Решение владельца Ж-314 п. 5 (дословно): «Разрешаю использовать имеющиеся локальные исторические 10-минутные бары за 2022–2025 годы для полноценного расчёта моделей главы 3, включая гибрид h1. Разрешение адресное и относится только к исторической постановке главы 3.»
Данные с датой ≥ 2026-01-01 не читаются; замки не снимаются. Все числа SBER и панели — исследовательские; full 2017–2025 — одно открытие.

| № | Гейт (наблюдаемый результат) | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Аудит данных: девять проверок блока п. 5 в `DATA/M10_2022_2025.md`, SHA17 файлов в `M10_2022_2025_SHA.csv` | `python3 -W ignore -m models_v2.gl3v.t4c2.m10audit --check` | `ok`, rc 0 | `m10audit --check`: ok (28.11); SHA 17 файлов, 9 проверок в отчёте |
| G2 | Граница `c1_m10` 2025-12-31: тест падает до правки, мутант «бар 2026 прошёл» ловится | `python3 -W ignore -m pytest -q tests/test_gl3v_t4_c1_m10_cut.py` | зелёный; до правки красный (протокол в EVIDENCE) | 7 passed; до правки границы был красный; мутанты bar_2026_passes, old_boundary_2022, last_day_2025_cut пойманы |
| G3 | Путь чтения отказывает на баре 2026 (тест на синтетике, реальные 2026 не читаются) | `python3 -W ignore -m pytest -q tests/test_gl3v_t4c2_m10.py` | зелёный | 10 passed |
| G4 | Склад M10 full (17 бумаг, даты ≤ 2025-12-31), PIT-проверка на реальных барах | `python3 -W ignore -m models_v2.gl3v.t4c2.m10full --check` | `ok` | ok; 48590 строк, max_date 2025-12-30, часть ≤ 2021 побитно = r2 |
| G5 | Регистрация full до счёта (4 пары `T4C2H1.*.full`) | `python3 -W ignore -m models_v2.gl3v.t4c2.fullreg` (сухой), затем `--write` | пары есть в реестре до файла результата | 4 пары T4C2H1.{F,D1r,C1k,C2k}.full зарегистрированы до расчёта; тест real_result: IDS ⊆ registered |
| G6 | F full на h1: цепочка D1 над B0 = L, замороженная на dev; dev-часть побитно = dev-единица | `python3 -W ignore -m models_v2.gl3v.common.zapusk start … -- python3 -W ignore -m models_v2.gl3v.t4c2.fullrun` | файл ряда создан, `dev-часть = dev` | ряд создан через zapusk; dev_check = 0.0 по всем рядам, n_common = n_dev; цепочка [D1], B0 = L |
| G7 | Отчёт `T4/C2/C2H1_FULL.md`: М17 full, D1 full, против 0,300 и трёх моделей, по годам, по бумагам, без 2022; подпись (47) | `python3 -W ignore -m models_v2.gl3v.t4c2.fullrep --check` | `ok` | ok (только проверка); шкала С 0,2998, шкала О 0,3476 — цель не достигнута |
| G8 | Разбор цикла 2 и карточка цикла 3 (h5, h22) до счёта | файлы `C3_ANALIZ.md`, `C3_CARD.md` существуют, порог p = 0,10 и R1 не менялись | да | да: оба файла созданы; порог и R1 не менялись |
| G9 | h5/h22 побитно прежние, закрытые проверки зелёные | `python3 -W ignore -m models_v2.gl3v.t4c2.rep --check`; `… hrep --check` | `ok (только проверка)` обе | обе ok (только проверка) |
| G11 | Лист Р4-T4C3: спецификация h1 шкалы О и регистрация 4 пар `T4C3H1.*.full` до счёта | `python3 -W ignore -m models_v2.gl3v.t4c3.h1reg --write`, затем `h1 run` через zapusk | пары в реестре до файла результата | 4 пары зарегистрированы до расчёта; zapusk R4T4C3-h1-O |
| G12 | Р4-T4C3: отчёт `C2H1_FULL_O.md` (генератор), прежний `C2H1_FULL.md` не тронут | `python3 -W ignore -m models_v2.gl3v.t4c3.h1rep --check` | `ok` | ok; М17 О гибрида 0,3690, цель 0,300 не достигнута, PIT max_abs 0 |
| G13 | Р4-T4C3: 38 пар C3 до счёта, ворота старта | `t4c3.reg --write`; `t4c3.run gate 5`; `gate 22` | пар: 38; ворота ок | пар: 38; ворота h5, h22 ок |
| G14 | Р4-T4C3: счёт dev h5, h22 через zapusk | `zapusk start … t4c3.run unit 5/22` | единицы `T4C3H*.unit_h*_O.pkl` | созданы; принятых ступеней нет, F ≡ B0 (h5 H 0,3708; h22 L 0,5265) |
| G15 | Р4-T4C3: C3_DEV.md, C3_FULL.md генератором | `python3 -W ignore -m models_v2.gl3v.t4c3.rep --check` | `ok` | ok; full h5 0,6110, h22 0,9314 (резерв B0, не достижение) |
| G16 | Р4-T4C3: тесты листа и соседей, закрытые проверки цикла 2 | `pytest -q tests/test_gl3v_t4c3_*.py tests/test_gl3v_t4c2_*.py`; `t4c2.rep/hrep/fullrep --check` | зелёные | 141 passed; три --check ok |
| G10 | Тесты листа и соседей (c1_m10 склад) зелёные | `python3 -W ignore -m pytest -q tests/test_gl3v_t4c2_*.py tests/test_gl3v_t4_c1_m10_cut.py tests/test_gl3v_t4_c1_dre.py` | все зелёные | 130 passed; c1_rep и c1_r2 --check: сверка ок |
