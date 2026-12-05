"""Лист В22-REG (сессия LightGBM): H22-90 (F3 и MON с feature_fraction_bynode = 0,5 и extra_trees) и H22-91 (линейные листья на 23 собственных); оценка распределением (полный набор строк + 8 возмущений схемы H22-60).
Только dev (t⁺ ≤ 31.12.2021). Карточки и порядок: docs/plany/lgbm/gipotezy_h22_r17/. Обучение членов, прореживание, слои, K1 — импорт `lgbm_h22bag`, `lgbm_h22s`, `lgbm_h22m` (не правятся).
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_h22r --data-root ROOT --base|--known|--mono-probe|--fit|--status|--table|--check|--dump-check`; `--check-cards`.
"""
