"""Лист В18-STAC (сессия LightGBM): H22-61…63 — внешние уровни матрицы h22 заменены стационарными преобразованиями; оценка распределением (полный набор строк + 8 возмущённых наборов схемы H22-60).
Только dev (t⁺ ≤ 31.12.2021). Карточки и порядок: docs/plany/lgbm/gipotezy_h22_r11/. Обучение членов, прореживание, слои, K1 — импорт `lgbm_h22bag`, `lgbm_h22m`, `lgbm_h22n` (не правятся).
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_h22s --data-root ROOT --base|--known|--fit|--status|--table|--check`; `--classify [--check]`; `--check-cards`.
"""
