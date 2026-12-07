"""В31-T19R: константы листа. h5 теста 2019, чтение (а): итоговая модель вида `P` на парах с целью ≤ 31.12.2018, слои КЛ1 и срез — замороженные значения круга 3.

Правило — Л-038 («Правила круга 5»), карточка — `docs/plany/lgbm/nh/t19r/KARTOCHKA.md`. Границы здесь — независимые литералы: охрана в `run.py` и тесты-мутанты их не подменяют.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
VID, GATE_ID = "P", "H5-T3.P.A.t19"
SEEDS = (42, 43, 44)
TRAIN_END = pd.Timestamp("2018-12-31")  # итоговая модель: цель пары не позже
KNOWN_END = pd.Timestamp("2017-12-31")  # граница круга 3 (известный ответ)
HIDE_FROM = pd.Timestamp("2018-12-31")  # цели позже этой даты (RV 2019 года) в памяти не держим до команды дирижёра
TEST_YEAR, VAL_YEAR = 2019, 2018
HP_YEAR = 2018  # год таблицы `hp_by_year`, как в круге 3 (параметры одинаковы для 2018 и 2019)
LAST = pd.Timestamp("2019-12-30")
TARGET_LAST = pd.Timestamp("2020-02-10")
N_TEST = 4284
TOL = 1e-12

OPORA_COMMON = REPO / "data/regen/gl3v_lgbm/nh/opora/OPORA_h5.parquet"
OPORA_RUN = REPO / "data/regen/gl3v_lgbm/nh/opora/OPORA_T2019_h5.parquet"
FROZEN_JSON = REPO / "data/regen/gl3v_lgbm/nh/h5/T19_P.json"
FROZEN_PQ = REPO / "data/regen/gl3v_lgbm/nh/h5/T19_P.parquet"
VAL18 = REPO / "data/regen/gl3v_lgbm/nh/t19e/VAL18_CHLENY.parquet"
OUT = REPO / "data/regen/gl3v_lgbm/nh/t19r"
DOC = REPO / "docs/plany/lgbm/nh/t19r"
VOROTA = REPO / "docs/plany/lgbm/VOROTA.csv"
EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
