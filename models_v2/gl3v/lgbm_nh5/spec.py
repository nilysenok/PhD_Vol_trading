"""В26-H5: константы, виды и пути. h5 на новой опоре HAR-J: действующая версия `H5-7.SREZ` (GF175 на 15 входах → КЛ1 → срез), три вида опоры P, O, PO.

Вид `N` — не вид: тот же код без опоры (гейт известного ответа). Карточка — `docs/plany/lgbm/nh/h5/KARTOCHKA.md`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
H, SEEDS, REFIT, N_TREES, GROUP = 5, (42, 43, 44), 2, 175, "F15"
NAME = "H5-7.SREZ"
VIEWS = ("P", "O", "PO")
ALL_VIEWS = ("N",) + VIEWS
EPS = 1e-10
CUT_DEV = pd.Timestamp("2021-12-31")
LIMIT = pd.Timestamp("2026-02-03")  # предел дат блока: дата прогноза и цели
DEV_YEARS = tuple(range(2017, 2022))
FULL_YEARS = tuple(range(2017, 2026))
LAM = 0.625  # шкала формы HAR-J
P_COLS = ("ln_f", "v_den", "v_nedelya", "v_mesyac", "v_skachok", "repl", "rannij")  # части HAR-J видов P и PO

OPORA = REPO / "data/regen/gl3v_lgbm/nh/opora/OPORA_h5.parquet"
OPORA_T19 = REPO / "data/regen/gl3v_lgbm/nh/opora/OPORA_T2019_h5.parquet"
OUT = REPO / "data/regen/gl3v_lgbm/nh/h5"
DOC = REPO / "docs/plany/lgbm/nh/h5"
VOROTA = REPO / "docs/plany/lgbm/VOROTA.csv"
REF_SERIES = REPO / "data/regen/gl3v_lgbm/h5a/H5-7.SREZ.h5.dev.parquet"
REF_DEV = 0.361472  # карточка H5-7: М17 dev версии (шесть знаков)
DEV_TOL, M17_TOL = 1e-12, 6e-7
EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # входы только чтением (features_pit_v3)


def uses_P(view: str) -> bool:
    return "P" in view


def uses_O(view: str) -> bool:
    return "O" in view


def card_path() -> Path:
    return DOC / "KARTOCHKA.md"


def series_path(view: str, stage: str = "DEV") -> Path:
    return OUT / f"{stage}_{view}.parquet"
