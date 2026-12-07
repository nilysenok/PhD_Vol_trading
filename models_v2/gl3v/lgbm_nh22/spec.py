"""Константы и пути листа В26-H22 (карточка `docs/plany/lgbm/nh/h22/KARTOCHKA.md`)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # входы только чтением (--data-root): панель признаков, сохранённые ряды
DOC = REPO / "docs/plany/lgbm/nh/h22"
DATA = REPO / "data/regen/gl3v_lgbm/nh/h22"
RAW = DATA / "raw"
OPORA = REPO / "data/regen/gl3v_lgbm/nh/opora/OPORA_h22.parquet"
OPORA_T19 = REPO / "data/regen/gl3v_lgbm/nh/opora/OPORA_T2019_h22.parquet"
VOROTA_CSV = REPO / "docs/plany/lgbm/VOROTA.csv"

LIMIT = pd.Timestamp("2026-02-03")  # последняя разрешённая дата блока (прогноза и цели)
CUT_DEV = pd.Timestamp("2021-12-31")
SEEDS, YEARS, MEMBERS = (42, 43, 44), (2017, 2018, 2019, 2020, 2021), ("F3", "MON")
VIDS = ("P", "O", "PO")
BASE = "base"  # без опоры: известный ответ
B_BAG = (1, 2, 3, 4)  # возмущённые наборы строк (схема lgbm_h22bag)

# столбцы опоры файла -> имена входов вида P; ln f считается из `f`
P_SRC = ("v_den", "v_nedelya", "v_mesyac", "v_skachok", "repl", "rannij")
P_COLS = ("nh_lnf", "nh_den", "nh_ned", "nh_mes", "nh_skach", "nh_repl", "nh_rann")

# действующие версии: имя -> (dev-ряд относительно data/regen/gl3v_lgbm, М17 dev строгое)
ACTING = {"ENS": ("H22-11.ENS.K", "h22m/H22-11.ENS.K.h22.dev.parquet", 0.434424), "ENSK1": ("H22-18.ENSK1.K", "h22m/H22-18.ENSK1.K.h22.dev.parquet", 0.417082)}
TOL_KNOWN = 1e-12


def uses_P(vid: str) -> bool:
    return vid in ("P", "PO")


def uses_O(vid: str) -> bool:
    return vid in ("O", "PO")
