"""Лист В10-KALK (сессия LightGBM): исправленный календарь торговых дней «как известно на день d» и версии `H22-11.ENS.K`, `H22-18.ENSK1.K` — счёт на dev и инструмент ворот.

Версии = те же определения и функции слоёв, что у `H22-11.ENS` и `H22-18.ENSK1` (`lgbm_h22g`, `lgbm_h22k`, импорт без правки); меняется только календарь даты цели:
файл `data/regen/gl3v_lgbm/kalendar/kalendar_pit.csv` вместо `data/calendar/torgovye_dni_moex.csv` + правило «год виден с 1 января». Правило календаря — `pitcal.py`.
Команды: `python3 -m models_v2.gl3v.lgbm_h22m --sha | --build-calendar | --dev | --cand K --nest | --dev-equal | --gate | --check [--data-root P]`. `--gate` открывает дирижёр.
"""
