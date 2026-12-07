"""В33-RYADY: пути, имена файлов, числа ворот (записанные, чтение А). Ничего не обучается; границы дат — отказ в коде."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
NH = REPO / "data/regen/gl3v_lgbm/nh"
OUT = NH / "ryady"
DOCS = REPO / "docs/plany/lgbm/nh/ryady"
HARJ = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady")
HJ = "HARJ_K14.L6250.J5-6-8-10-12.W62.U125"
PREFIX = "LGBM_NH"
LIMIT = pd.Timestamp("2026-02-03")  # предел дат: строка и цель не позже; предикат чтения date < LIMIT + 1 день
BOUND = LIMIT + pd.Timedelta(days=1)
SEEDS = (42, 43, 44)
END_A, END_B = 2025, pd.Timestamp("2025-12-31")  # А: год даты прогноза ≤ 2025; Б: дата цели ≤ 31.12.2025
VAL_LAST = pd.Timestamp("2018-12-31")

# версия -> (горизонт, окно, имя версии в столбце `versiya`, записанное М17 чтение А, источник числа)
GATES = {
    "h1": (1, "full", "H1-N.OBA.P", 0.359757),
    "h5": (5, "full", "H5-NHS.DS", 0.625507),
    "h22": (22, "full", "H22-NHS.DS", 0.848841),
    "h22k1": (22, "full", "H22-NHS.DS.K1", 0.823033),
    "T19_h1": (1, "T2019", "H1-N.OBA.PO.T19", 0.267570),
    "T19_h1P": (1, "T2019", "H1-N.OBA.P.T19", 0.266391),
    "T19_h5": (5, "T2019", "H5-T2.N+O.t19", 0.371057),
    "T19_h22": (22, "T2019", "H22-NH.P.t19", 0.415257),
    "T19_h22k1": (22, "T2019", "H22-NH.P.t19.K1", 0.396870),
}
# чтение Б (Л-037, В29-PROV3; у теста 2019 чтения равны)
GATES_B = {"h1": 0.359885, "h5": 0.625923, "h22": 0.851982, "h22k1": 0.826227}
SRC = {
    "h1": NH / "h1/H1-N.OBA.P.series.parquet",
    "h5": NH / "sloj/H5-NHS.DS.full.series.parquet",
    "h22": NH / "sloj/H22-NHS.DS.full.series.parquet",
    "T19_h5": NH / "t19e/T19E_N+O.parquet",
    "T19_h22": NH / "h22/H22-NH.P.t19.series.parquet",
}
H1T19 = {"PO": "T19_h1", "P": "T19_h1P"}
# записанные полные знаки теста 2019 h1 (VOROTA_REZULTAT.csv): тест, валидация 2018
H1T19_CSV = {v: REPO / f"docs/plany/lgbm/nh/h1/H1-N.OBA.{v}.T19/VOROTA_REZULTAT.csv" for v in H1T19}


def series_name(key: str) -> str:
    return f"{PREFIX}_{key}"


def h1t19_path(vid: str) -> Path:
    return OUT / f"H1T19_{vid}.geo.parquet"


def read(path: Path, **kw) -> pd.DataFrame:
    """parquet со строками `date < 2026-02-04` (предикат при чтении); отложенная выборка не открывается."""
    d = pd.read_parquet(path, filters=[("date", "<", BOUND)], **kw)
    d["date"] = pd.to_datetime(d["date"])
    return d


def check_limit(df: pd.DataFrame, cols=("date", "tp")) -> None:
    """Отказ до счёта: дата прогноза или цели позже 2026-02-03."""
    for c in cols:
        if c in df.columns and len(df) and pd.to_datetime(df[c]).max() > LIMIT:
            raise RuntimeError(f"{c}: {pd.to_datetime(df[c]).max().date()} позже {LIMIT.date()}")
