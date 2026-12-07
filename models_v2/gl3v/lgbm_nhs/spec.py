"""В27-SLOJ: константы и пути слоя `S` (карточка `docs/plany/lgbm/nh/sloj/KARTOCHKA.md`). Слой накладывается на готовые ряды; обучений нет."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # входы только чтением
REG = REPO / "data/regen/gl3v_lgbm"
OPORA = REG / "nh/opora"
OUT = REG / "nh/sloj"
DOC = REPO / "docs/plany/lgbm/nh/sloj"
VOROTA = REPO / "docs/plany/lgbm/VOROTA.csv"

HORIZONS = (1, 5, 22)
SEEDS = (42, 43, 44)
YEARS = (2017, 2018, 2019, 2020, 2021)
CUT_DEV = pd.Timestamp("2021-12-31")
LIMIT = pd.Timestamp("2026-02-03")  # предел дат блока
D_STAR = pd.Timestamp("2018-12-31")  # тест 2019: пары слоя замораживаются на конец валидации
FORMS = ("P", "PS", "DS")  # P — ряд круга 2; PS = P + S; DS = D + S
FORM_NAME = {"P": "P", "PS": "P+S", "DS": "D+S", "D": "D"}
ACTING_M17 = {1: 0.267819, 5: 0.361472, "22a": 0.434424, "22b": 0.417082}  # известный ответ (Л-034)
P_M17 = {1: 0.267446, 5: 0.369732, "22a": 0.447892, "22b": 0.429803}
GATE_ID = {1: "H1-NHS", 5: "H5-NHS", 22: "H22-NHS"}


def gate_name(h: int, form: str, mode: str) -> str:
    """Имя кандидата в VOROTA.csv: `H5-NHS.PS.full` / `H5-NHS.DS.t19`."""
    return f"{GATE_ID[h]}.{form}.{mode}"


def opora_path(h: int) -> Path:
    return OPORA / f"OPORA_h{h}.parquet"
