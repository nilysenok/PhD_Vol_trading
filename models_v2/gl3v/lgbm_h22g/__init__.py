"""Лист В6-H22G (сессия LightGBM): режим full и одноразовые ворота для `H22-11.ENS` (½ ln F3 + ½ ln MON → срез → пол → потолок → календарь) и `H22-10.S4` (то же без MON).

Слои — функции `lgbm_h22a` и `lgbm_h22c` без изменений; окна и чтение F3 / панели — `lgbm_h22f`; здесь — ряд MON full (sha по байтам), календарь окна full и ворота.
Команды: `python3 -m models_v2.gl3v.lgbm_h22g --cand K --sha | --dev-equal | --gate | --check [--data-root P]`. `--gate` открывает дирижёр.
"""
