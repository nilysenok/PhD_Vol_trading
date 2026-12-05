"""Лист В23-LOSS (сессия LightGBM): H22-96 (оба члена с objective = gamma на RV, пары IRAO вне обучения) и H22-97 (веса строк, затухающие по времени, полупериод 3 года); оценка распределением
(полный набор строк + 8 возмущений схемы H22-60). Только dev (t⁺ ≤ 31.12.2021). Карточки и порядок: docs/plany/lgbm/gipotezy_h22_r18/. Обучение членов, прореживание, слои, K1 — импорт
`lgbm_h22bag`, `lgbm_h22s`, `lgbm_h22m`, `lgbm_h22r` (не правятся).
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_h22l --data-root ROOT --base|--known|--fit|--status|--table|--check|--dump-check`; `--check-cards`.
"""
