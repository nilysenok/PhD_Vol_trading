"""Лист В13-H5A (сессия LightGBM): версия `H5-7.SREZ` = `UPR8.LG5.GF175` → ступень «срез» (карточка `docs/plany/lgbm/gipotezy_h5_r2/H5-7.md`) и инструмент ворот h5.

Обучений нет: слой над сохранёнными рядами GF175 (зёрна 42, 43, 44; КЛ1 PIT). Срез — `lgbm_h22a.layers.xs` (импорт без правки), якорь m252 — `lgbm_h22a.anchors.roll_anchors`,
вес w — один на дату по QLIKE закрытых пар (t⁺ ≤ d) из сетки 0; 0,125; …; 1 (`layer.py`).
Команды: `python3 -m models_v2.gl3v.lgbm_h5a --sha | --dev-equal --cand H5-7.SREZ --data-root P | --gate --cand H5-7.SREZ --data-root P | --check --cand H5-7.SREZ`.
`--gate` — единственная команда, читающая окно после 2021 (ряды `_add_`); запускает только дирижёр после строки в `docs/plany/lgbm/VOROTA.csv`.
"""
