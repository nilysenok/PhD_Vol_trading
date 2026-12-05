# GATES — лист В21-RAZB (проверяющий, расследование H22-61…63), 05.12.2026

Записан 2026-12-05 16:17 MSK (`date`), до первой пробы; EVIDENCE заполнены 16:44. Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; R = `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. Скрипты — `docs/plany/lgbm/proverka/STAC/*.py`; ряды — `data/regen/gl3v_lgbm/prov_stac/`. Список гипотез — `GIPOTEZY.md`. Отступления от задания: шаг 2018 добавлен в пробы после просмотра таблиц 2019 / 2021 (набор проб на 2018 — P0, P1x, P3, P4, P10, P11 и P4_w / P10_w / P10n — 18 моделей); пробы P9, P10, P11, P1x, P10n, P4_w, P10_w добавлены после просмотра первых проб (список — `VERIFY_STAC.md`); всего 80 моделей ≤ 90.

## G1 — список гипотез (≥ 5 + свои) и план проверки записаны до первой пробы
CHECK: ls -lT docs/plany/lgbm/proverka/STAC/GIPOTEZY.md ; ls -lTtr data/regen/gl3v_lgbm/prov_stac | sed -n 2p
EXPECT: mtime GIPOTEZY ≤ времени первой записи в data/regen/gl3v_lgbm/prov_stac/
EVIDENCE: GIPOTEZY.md 16:17:19; первый файл prov_stac 16:18:50 (G2); первая проба-обучение — 16:22 — закрыт

## G2 — преобразования воспроизведены своим кодом на 10 базах × 4 вида × 40 датах; значения = матрице `lgbm_h22s`; усечение по d не меняет значение
CHECK: python3 -W ignore docs/plany/lgbm/proverka/STAC/g2_transform.py
EXPECT: max |Δ| ≤ 1e-12; усечение: 0; все 271 столбец по имени совпали
EVIDENCE: 271 из 271 столбцов, max |Δ| = 2.487e-14; 1600 значений: max |моё − их полный| = 2.66e-15, max |их усечённый − их полный| = 0.00e+00, моё = матрица 2.66e-15; мутант (центрированное окно) отличается на 1.166e-02; классы 140 / 44 / 27 — 0 расхождений с KLASSIFIKACIYA.csv — закрыт

## G3 — прогрев, пустые значения и число строк: 61 против 63
CHECK: python3 -W ignore docs/plany/lgbm/proverka/STAC/g3_nan_rows.py
EXPECT: n_fit 61 = 63 = мой; таблица доли пустых по шагам
EVIDENCE: n_fit = 6297 / 10581 / 14865 / 19183 / 23467 у всех трёх, n_test совпал (True); пустых в обучении у 108: 22.3 % → 6.0 %; у 23 собственных 0.39 % → 0.10 %; G3_pustye_i_stroki.csv — закрыт

## G4 — без обучения: разложение прогнозов, деревья, диапазоны
CHECK: python3 -W ignore docs/plany/lgbm/proverka/STAC/g4_diag.py
EXPECT: таблицы G4_*.csv
EVIDENCE: G4_razlozhenie_proglozov.csv, G4_derevya_nabory.csv, G4_diapazon.csv записаны; 2019: sd рыночного прогноза ENS 61 — 0.347, 234 — 0.131, 63 — 0.077 (факт 0.371); вне диапазона обучения: уровни 50–59 %, 108 — 4–14 % — закрыт

## G5 — известные ответы проб: «все 234 как есть» совпадает с сохранённым рядом побитно; моё обучение на матрице проверяемого листа = H22-61 b00 s42 побитно
CHECK: python3 -W ignore docs/plany/lgbm/proverka/STAC/g6_table.py | grep известный
EXPECT: P0 и P1x: max |Δ| = 0 на всех шагах и членах
EVIDENCE: P0 (шаги 2018, 2019, 2021 × F3, MON): max |Δ ln F| = 0.000e+00 (6 из 6); P1x: max |Δ raw| = 0.000e+00 (6 из 6); моя сборка 271 (P1) отличается на 0.39–0.53 при различии матриц 2.5e-14 (вычислительный шум леса) — закрыт

## G6 — пробы обучены (≤ 90 моделей), таблица «вариант — шаги — деревья»
CHECK: python3 -W ignore docs/plany/lgbm/proverka/STAC/g6_table.py | tail -1 ; python3 -W ignore docs/plany/lgbm/proverka/STAC/g9_layers.py
EXPECT: обученных моделей ≤ 90; таблица под слоями
EVIDENCE: обученных моделей (json-мета проб; P5 = 2 на пару): 80; G6_probes.csv, G8_masshtab.csv, G9_pod_sloyami.csv; таблица в VERIFY_STAC.md — закрыт

## G7 — каждая гипотеза закрыта явно; вердикт
CHECK: РУЧНОЙ — вердикт — вывод из таблиц G2–G6, G9, G10; числа в VERIFY_STAC.md
EXPECT: таблица гипотез без пустых строк
EVIDENCE: VERIFY_STAC.md: Г1a, Г1b, Г1d, Г1e, Г2, Г3, Г4, Г5a, Г5b, Г5c, Г5d отброшены числами; Г1c — заполнение медианой отброшено (P10n), начало панели — частично; Г6 подтверждена. Вердикт: причина названа и воспроизведена пробой (P10, P1x, P6, P9 против P4, P11, P7) — закрыт

## G8 — запреты: только dev, отказ в моём коде; запрещённые файлы не читались; проверяемое не правилось; git add не делался
CHECK: git status --short | grep -E 'models_v2/gl3v/lgbm_h22(s|bag|n)|test_gl3v_lgbm_h22s|gipotezy_h22_r11' | grep -v '^??' | wc -l ; grep -n "guard_dates" docs/plany/lgbm/proverka/STAC/lib.py
EXPECT: 0; отказ по дате в lib.py
EVIDENCE: 0; lib.py:39–42 guard_dates (дата > 2021-12-31 или ≥ 2026-03-02 — SystemExit), :72 при загрузке панели, :146 при построении пар; запись только в docs/plany/lgbm/proverka/STAC/ и data/regen/gl3v_lgbm/prov_stac/; `--gate` не запускался — закрыт

## G9 — тест автора запущен как есть
CHECK: python3 -m pytest -q tests/test_gl3v_lgbm_h22s.py
EXPECT: 16 passed
EVIDENCE: 16 passed, 13 warnings in 5.26s — закрыт

## ABANDON (только с причиной)
(нет)

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
