"""Лист В10-H22M5 (сессия LightGBM): три структурно других члена ансамбля h22 (линейные листья H22-29, сильно рандомизированные деревья H22-30, прореженные пары H22-31)
третьим членом (вес ⅓ в лог-шкале) под слоями ENS; только dev (t⁺ ≤ 31.12.2021).

Карточки: docs/plany/lgbm/gipotezy_h22_r5/. Слои — models_v2/gl3v/lgbm_h22a, lgbm_h22c (импорт без правки); схема обучения — t3c3 (F3), t3c11 (MON), только чтение.
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_h22n --data-root ROOT --known|--fit|--status|--nest|--table|--check`.
"""
