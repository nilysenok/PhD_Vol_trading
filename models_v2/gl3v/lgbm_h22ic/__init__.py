"""Лист В20-IC (сессия LightGBM): H22-71 (interaction_constraints «собственные | внешние» у F3 и MON) и H22-72 (монотонность MON14); оценка распределением (полный набор строк + 8 возмущений схемы H22-60).
Только dev (t⁺ ≤ 31.12.2021). Карточки и порядок: docs/plany/lgbm/gipotezy_h22_r14/. Обучение членов, прореживание, слои, K1 — импорт `lgbm_h22bag`, `lgbm_h22s`, `lgbm_h22m` (не правятся).
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_h22ic --data-root ROOT --base|--known|--groups|--fit|--status|--table|--check|--dump-check|--control`; `--check-cards`.
"""
