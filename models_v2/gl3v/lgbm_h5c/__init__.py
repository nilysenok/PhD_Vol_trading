"""Лист В15-H5X (сессия LightGBM, h5, рычаг 5): GF175 по тикерам, с HAR-опорой (init_score), с признаками объёма и диапазона дня h1; только dev (t⁺ ≤ 31.12.2021).

Карточки — `docs/plany/lgbm/gipotezy_h5_r6/H5-20.md`…`H5-23.md`, порядок и правило приёма — `PORYADOK.md`. Пакеты `lgbm_h5a`, `lgbm_h5b`, `lgbm_h1a` только импортируются; этот пакет не импортируется пакетами ворот.
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root R MODE` (см. `__main__.py`).
"""
