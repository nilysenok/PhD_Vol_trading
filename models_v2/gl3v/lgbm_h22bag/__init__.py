"""Лист В17-BAG (сессия LightGBM): H22-60 — усреднение членов F3 и MON ансамбля h22 по B = 16 моделям на случайно прореженных (2 % пар, блоками по дате) обучающих наборах шага;
только dev (t⁺ ≤ 31.12.2021). Карточка и порядок: docs/plany/lgbm/gipotezy_h22_r10/. Схема обучения члена — `lgbm_irao.probe.fit_model` (импорт), слои и К1 — `lgbm_h22n.ens`, `lgbm_h22m` (импорт).
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_h22bag --data-root ROOT --check-cards|--base|--known|--fit|--status|--table|--check`.
"""
