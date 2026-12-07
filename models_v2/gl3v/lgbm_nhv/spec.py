"""В27-VAL18: константы, пути, правило выбора вида. Карточка — `docs/plany/lgbm/nh/val18/KARTOCHKA.md` (записана до первого обучения).

Валидация 2018 прогона теста 2019: даты прогноза 2018 года с целью ≤ 31.12.2018; читаются только строки с датой < 2019-01-01 (предикат при чтении).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # входы только чтением (--data-root)
OPORA = REPO / "data/regen/gl3v_lgbm/nh/opora"
OUT = REPO / "data/regen/gl3v_lgbm/nh/val18"
DOC = REPO / "docs/plany/lgbm/nh/val18"
T19_DOC = REPO / "docs/plany/lgbm/nh/t19"

UNTIL = pd.Timestamp("2019-01-01")  # первая нечитаемая дата (предикат: дата < UNTIL)
VAL_FIRST, VAL_LAST = pd.Timestamp("2018-01-01"), pd.Timestamp("2018-12-31")
TRAIN_END = pd.Timestamp("2017-12-31")  # обучающие пары прогона: цель не позже
SEEDS = (42, 43, 44)
VIEWS = ("P", "O", "PO")  # порядок простоты
ALL_VIEWS = ("N",) + VIEWS  # N — тот же код без опоры (справка и известный ответ)
HORIZONS = (1, 5, 22)
TIE_REL = 1e-3  # разность меньше 0,1 % от наименьшей — равенство (порядок P, O, PO)
KNOWN = {1: 0.3610, 5: 0.444393, 22: 0.3908}  # `T19_NH.md` (h1, h22 — 4 знака) и `T19_NH_H5_GRID.csv` P14 (h5, шесть знаков)
KNOWN_TOL = {1: 6e-5, 5: 1e-6, 22: 6e-5}
KNOWN_N_ROWS_H5 = 4233
NAME = {1: "H1-5.OBA", 5: "H5-7.SREZ", 22: "H22-11.ENS.K"}


def opora_general(h: int) -> Path:
    return OPORA / f"OPORA_h{h}.parquet"


def opora_run(h: int) -> Path:
    return OPORA / f"OPORA_T2019_h{h}.parquet"


def part_path(h: int, view: str) -> Path:
    return OUT / f"VAL18_h{h}_{view}.json"


def select(scores: dict) -> str:
    """Вид с наименьшей М17 валидации 2018; все виды в пределах 0,1 % от наименьшей считаются равными — выбирается первый в порядке P, O, PO. Видит только оценки."""
    if set(scores) != set(VIEWS):
        raise ValueError(f"оценки нужны ровно по видам {VIEWS}")
    best = min(scores.values())
    return next(v for v in VIEWS if scores[v] <= best * (1.0 + TIE_REL))
