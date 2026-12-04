"""Лист В5-H22C (сессия LightGBM): S4 «срез → пол → потолок → календарь» и ансамбли F3 × MON, F3 × EQ22 под слоями; только dev, обучений бустинга нет.

Карточки: docs/plany/lgbm/gipotezy_h22_r2/H22-8, -9, -10, -11, -12. Слои «срез» и «пол» — models_v2/gl3v/lgbm_h22a (импорт без правки).
Запуск: `python3 -m models_v2.gl3v.lgbm_h22c --check|--write|--nest --data-root ROOT`.
"""
