"""Лист В18-H5TURN: h5 — всплеск оборота z̃(turn5) и доля ночной дисперсии z̃(onsh22) входами GF175 (только dev; поверх КЛ1 → срез).

Карточки — `docs/plany/lgbm/gipotezy_h5_r9/H5-50.md`, `H5-52.md`, порядок и правило приёма — `PORYADOK.md`. Определения признаков — `gipotezy_h5_r8/diag/r8feat.py` (импорт без правки).
Пакеты `lgbm_h5a`, `lgbm_h5b`, `lgbm_h5c` только импортируются; этот пакет не импортируется пакетами ворот.
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root R MODE` (см. `__main__.py`).
"""
