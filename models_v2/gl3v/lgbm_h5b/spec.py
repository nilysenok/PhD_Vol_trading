"""Константы, конфигурации, известные ответы и пути листа В14-H5R5 (h5, уровень рынка входом модели; только dev).

Определения входов — `docs/plany/lgbm/gipotezy_h5_r5/PORYADOK.md` разд. 3; после регистрации (REGISTR.md) не меняются. Закрытые пакеты (`upr8`, `t3*`, `lgbm_h5a`) только импортируются.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "docs/plany/lgbm/gipotezy_h5_r5"
TABLES = DOC / "tablitsy"
OUT = REPO / "data/regen/gl3v_lgbm/h5b"
CUT = pd.Timestamp("2021-12-31")  # dev: дата цели t⁺ ≤ 31.12.2021
H, SEEDS, REFIT = 5, (42, 43, 44), 2
N_TREES, GROUP = 175, "F15"  # GF175: 175 деревьев, 15 входов
ANCHORS = (2017, 2019, 2021)
YEARS = (2017, 2018, 2019, 2020, 2021)
MIN_TICKERS = 12  # бумаг со значением на дату для рыночного входа
WIN_SHORT, WIN_MID, WIN_LONG, MIN_LONG = 5, 22, 252, 126
SHIFT = 252  # контроль «сдвиг»: циклически на 252 сессии

PANEL_REL = "moex_volatility/data/features/features_all.parquet"
PIT_REL = "data/regen/features_pit_v3.parquet"
SERIES_DEV = "data/regen/gl3v/UPR8/UPR8.LG5.GF175_dev_s{s}.parquet"  # только `_dev_`
T19_REL = "data/regen/gl3v_lgbm/t19/UPR8.LG5.GF175.t19.s{s}.parquet"

LEVEL = ("M1", "M5", "M22", "D1", "D5", "D22")  # H5-18
REGIME = ("DISP", "SHARE")  # добавка H5-19
SHIFTED = {"H5-18": ("M1", "M5", "M22"), "H5-19": ("M1", "M5", "M22", "DISP", "SHARE")}  # ряды даты, которые сдвигает контроль «сдвиг» (D пересчитываются)


@dataclass(frozen=True)
class Config:
    """id; ступень (B0 | H5-18 | H5-19); контроль (None | S — сдвиг 252 | C — константа); добавленные входы."""
    id: str
    stage: str
    control: str | None
    extra: tuple


CONFIGS = {c.id: c for c in (
    Config("B0", "B0", None, ()),
    Config("H5-18", "H5-18", None, LEVEL), Config("H5-18.S", "H5-18", "S", LEVEL), Config("H5-18.C", "H5-18", "C", LEVEL),
    Config("H5-19", "H5-19", None, LEVEL + REGIME), Config("H5-19.S", "H5-19", "S", LEVEL + REGIME), Config("H5-19.C", "H5-19", "C", LEVEL + REGIME))}
STAGES = ("H5-18", "H5-19")
N_MODELS = len(CONFIGS) * len(SEEDS) * len(ANCHORS)  # 63

# известные ответы (допуски объявлены в PORYADOK.md до счёта)
REF_DEV_BASE, REF_DEV = 0.3693627561804216, 0.361472
REF_T19_BASE, REF_T19 = 0.404545, 0.386889
LNF_TOL, M17_TOL = 1e-9, 5e-7
PLANKA = 0.3794  # тест 2019: +2 % к цели 0,372
# известные числа судьи (круг 2: GF175 → H5-7, STUPENI.csv), допуск 0,005 п. п.
JUDGE_REF = {"эффект dev, %": 2.14, "лет лучше из 5": 4, "бумаг лучше из 17": 11, "эффект без хвоста 2019, %": 1.42, "эффект без MTLR, %": 1.46}
JUDGE_YEARS = (3.12, 2.01, 4.40, 2.02, -1.80)
JUDGE_SEEDS = (2.16, 2.15, 2.09)
JUDGE_P = 0.0068

# условия приёма (V12)
MIN_EFF, MIN_YEARS, WORST, MIN_TICK, P_DM, HALF = 0.5, 3, -2.0, 10, 0.10, 0.5
TAIL_FROM, TAIL_ROWS = pd.Timestamp("2019-12-31"), 85


@dataclass(frozen=True)
class Paths:
    """Входы (root — data-root) и выходы."""
    root: Path = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
    out: Path = OUT
    tables: Path = TABLES
    doc: Path = DOC
    ref_root: Path = REPO  # где лежат ряды теста 2019 (data/regen/gl3v_lgbm/t19)

    def panel(self) -> Path:
        return Path(self.root) / PANEL_REL

    def pit(self) -> Path:
        return Path(self.root) / PIT_REL

    def series(self, s: int) -> Path:
        return Path(self.root) / SERIES_DEV.format(s=s)

    def t19(self, s: int) -> Path:
        return Path(self.ref_root) / T19_REL.format(s=s)
