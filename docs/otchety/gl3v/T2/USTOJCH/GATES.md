# GATES — лист Р5-XGB (XGBoost: устойчивость h22 и HYDR), 28.11.2026

Без новой оптимизации (блок п. 6.3): только сохранённые ряды FIX. Строки ≥ 2026-03-02 не читаются (read_frame режет по 2025 для dev; full — через путь М17 full, как в stat).

| id | результат | CHECK | EXPECT | EVIDENCE |
|----|-----------|-------|--------|----------|
| G1 | М17 XGBoost по бумагам (17), dev и full, h = 1, 5, 22, воспроизводит FIX | `python3 -m models_v2.gl3v.t2ust.build --check` | rc 0; М17 full 0,3751 / 0,6321 / 1,0750 (допуск 5e-4) | pending |
| G2 | вклад HYDR по h: М17 − М17 без HYDR; доля вклада | CSV `USTOJCH_HYDR.csv` | строки h1, h5, h22 | pending |
| G3 | LOTO М17 по всем 17 бумагам, диапазон h22 против 1,100 | CSV `USTOJCH_LOTO.csv` | 17 × 3 строк | pending |
| G4 | цель без HYDR, без 2022, без обоих — справочно | CSV `USTOJCH_CEL.csv` | 3 h × 4 варианта | pending |
| G5 | устойчивость по годам: число лет лучше/хуже HAR-J и LightGBM | CSV `USTOJCH_YEARS.csv` | годы 2018–2025 + full | pending |
| G6 | чувствительность к зерну (s42/43/44 там, где есть) | CSV `USTOJCH_SEED.csv` | h22 три зерна | pending |
| G7 | причина влияния HYDR: уровень RV, выбросы, смещение ln F − ln RV | CSV `USTOJCH_WHY.csv` | HYDR и медиана остальных | pending |
| G8 | итог «устойчив / зависит от …» и сверка простоты h1/h22 с `U/S` и `NI_FIX.csv` (без пересчёта) | `USTOJCH.md` | оба раздела | pending |
| G9 | генератор `--write`/`--check` по снимку входов; `--check` не пишет | `python3 -m models_v2.gl3v.t2ust.build --check` | rc 0 | pending |
| G10 | тесты: известный ответ LOTO на синтетике, мутант «бумага не исключена», мутант «HYDR не из таблицы» | `python3 -m pytest tests/test_gl3v_t2ust_*.py -q` | passed | pending |
