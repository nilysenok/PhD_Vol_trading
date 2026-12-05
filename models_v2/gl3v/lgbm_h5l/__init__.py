"""Лист В20-H5L: h5 — функция потерь gamma (H5-63), цель «среднее ln RV дней t+3…t+7» (H5-62), ежегодное дообучение TR (H5-64). Только dev; поверх — КЛ1 → срез.

Карточки — `docs/plany/lgbm/gipotezy_h5_r11/H5-62.md`, `H5-63.md`, `H5-64.md`, порядок и правило приёма — `PORYADOK.md`.
Пакеты `lgbm_h5a`, `lgbm_h5b`, `lgbm_h5c`, `lgbm_h5v` только импортируются; этот пакет не импортируется пакетами ворот.
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_h5l --data-root R MODE` (см. `__main__.py`).
"""
