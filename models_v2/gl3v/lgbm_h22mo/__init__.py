"""Лист В20-MON (сессия LightGBM): H22-70 — «только MON» в мире BAG (вес F3 = 0 под слоями ENS.K) на сохранённых рядах листа В17-BAG; обучений нет, только dev (t⁺ ≤ 31.12.2021).
Карточка и порядок: docs/plany/lgbm/gipotezy_h22_r13/. Ряды, слои, К1 и метрики R2 — импорт из `lgbm_h22bag`, `lgbm_h22n`, `lgbm_h22m`, `lgbm_h22k`, `lgbm_h22c` (без правки).
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_h22mo --data-root ROOT --base|--table|--check`, `--check-cards`. Выбор члена сделан после просмотра dev (пометка во всех таблицах).
"""
