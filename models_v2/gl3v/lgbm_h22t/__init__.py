"""Лист В15-H22T (сессия LightGBM): рычаг 1 владельца для h22 — обучение по каждому тикеру отдельно; только dev (t⁺ ≤ 31.12.2021).

Карточки H22-40 (F3 по тикерам), H22-41 (усадка: init_score = общая F3), H22-42 (MON по тикерам): docs/plany/lgbm/gipotezy_h22_r7/.
База — H22-11.ENS.K (М17 dev 0,434424), строка «с исключением задетых пар IRAO» (F3x, MONx) — отдельно от рычага.
Закрытые модули (t3, t3c3, t3c7, t3c11, lgbm_h22a/c/g/m, lgbm_h22n) только импортируются.
Запуск: `python3 -W ignore -m models_v2.gl3v.lgbm_h22t --data-root ROOT --base|--known|--fit KIND|--status|--table|--check|--audit`.
"""
