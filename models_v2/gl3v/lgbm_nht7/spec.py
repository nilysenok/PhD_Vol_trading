"""В32-T19G: кандидаты (14, без `S`), окно выбора, пути. Карточка — `docs/plany/lgbm/nh/t19g/KARTOCHKA.md` (до счёта; список и правило не меняются).

Кандидаты и их имена — `lgbm_nht5.spec` (без `_S`): именно их понимает `lgbm_nht5 --t19 --cand X`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nht5 import spec as S5

REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "docs/plany/lgbm/nh/t19g"
OUT = REPO / "data/regen/gl3v_lgbm/nh/t19g"
DATE_LT = pd.Timestamp("2019-01-01")  # дата прогноза строго раньше
TP_LE = pd.Timestamp("2018-12-31")  # дата цели не позже
YEARS = (2017, 2018)
SEEDS = S5.SEEDS
TIE_REL = S5.TIE_REL  # 0,1 % от наименьшей М17
WIDTH = 60
COLS = ["date", "ticker", "rv", "tp"] + [f"G_s{s}" for s in SEEDS]
PATHS = {
    "N": REPO / "data/regen/gl3v_lgbm/h5a/H5-7.SREZ.full.h5.parquet",
    "P": REPO / "data/regen/gl3v_lgbm/nh/h5/DEV_P.parquet",
    "O": REPO / "data/regen/gl3v_lgbm/nh/h5/DEV_O.parquet",
    "PO": REPO / "data/regen/gl3v_lgbm/nh/h5/DEV_PO.parquet",
}
# VIDY.md (круг 2): М17 года по году даты прогноза — известный ответ членов
VIDY = {"N": (0.2867, 0.4358), "P": (0.2966, 0.4386), "O": (0.3007, 0.4153), "PO": (0.3205, 0.4226)}


def candidates() -> list:
    """14 кандидатов в порядке `lgbm_nht5` (по числу членов), без слоя `S`."""
    return [c for c in S5.candidates() if not c.s]


def parse(name: str):
    """Кандидат по имени — разбором пакета `lgbm_nht5` (`by_name`); `_S` и неизвестные имена отвергаются."""
    c = S5.by_name(name)
    if c.s:
        raise KeyError(f"{name!r}: слой S не входит в 14 кандидатов")
    return c
