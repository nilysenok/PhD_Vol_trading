"""C10 диагностики (arhitektor, лист Р7-ARH10, толкование (71)): кадр dev «ядро HAR-J + признаки + каналы + гибриды».

Только чтение сохранённых рядов и панели dev (t⁺ ≤ 2021-12-31, проверяется); full не читается; пишет только stdout.
Числа — «потолок / просмотр» (до регистрации C10, не выбор и не регистрация эффекта).
Ядро: HAR-J FINAL `T1-FULL-FINAL` как в FIX R8: h1, h5 — КЛ1 (ряд KAL), h22 — КЛ0 (ряд KAL f/c).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C9/diag"))
import c9_common as C  # noqa: E402
from models_v2.gl3v.common import data  # noqa: E402
from models_v2.gl3v.t4c7 import inputs as c7in  # noqa: E402

END = pd.Timestamp("2021-12-31")
KAL = ROOT / "data/regen/gl3v/KAL"
M10 = ROOT / "data/regen/gl3v/T4/C1_m10_tables.r2.parquet"
CORE_KL = {1: "KL1", 5: "KL1", 22: "KL0"}
qlike, m17, dm, row, shift_sessions = C.qlike, C.m17, C.dm, C.row, C.shift_sessions


def guard(df: pd.DataFrame) -> None:
    for c in ("date", "tp"):
        if c in df and pd.to_datetime(df[c]).max() > END:
            raise SystemExit(f"сторож dev: {c} > {END.date()}")


def core(h: int) -> pd.DataFrame:
    """Ключ (date, ticker, tp, y) и ln F ядра HAR-J FINAL (как в FIX R8) — lk; lk_raw — без КЛ."""
    d = pd.read_parquet(KAL / f"KAL.HARJ.KL1.dev.h{h}.parquet")
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    guard(d)
    raw = np.log(d["f_s0"].to_numpy() / d["c_s0"].to_numpy())
    d["lk_raw"] = raw
    d["lk"] = np.log(d["f_s0"].to_numpy()) if CORE_KL[h] == "KL1" else raw
    d = d.rename(columns={"rv": "y"})[["date", "ticker", "tp", "y", "lk", "lk_raw"]]
    return d.sort_values(["date", "ticker"]).reset_index(drop=True)


def panel() -> pd.DataFrame:
    p = data.load("dev", features="mix")
    guard(p)
    return p


def m10() -> pd.DataFrame:
    t = pd.read_parquet(M10)
    t["date"] = pd.to_datetime(t["date"])
    guard(t)
    return t


def channels(h: int) -> pd.DataFrame:
    """Каналы X (XGBoost) и L (LightGBM) по C7 (геометрический ансамбль зёрен), dev: date, ticker, lx, ll."""
    f = c7in.frame(h, "dev")
    f["date"] = pd.to_datetime(f["date"])
    guard(f)
    return f[["date", "ticker", "lx", "ll"]]


def hybrids(h: int, key: pd.DataFrame) -> dict:
    """Принятые гибриды C8/C9 dev, выровненные по (date, ticker) ключа: ln F."""
    out = {}
    spec = {1: [("T4C8H1.unit_h1_O.pkl", "F", "HH½")],
            5: [("T4C8H5.unit_h5_O.pkl", "F", "P5½"), ("T4C9H5.unit_h5_O.pkl", "F5c", "F5c")],
            22: [("T4C8H22.unit_h22_O.pkl", "M22", "M22"), ("T4C9H22.unit_h22_O.pkl", "HS22", "HS22")]}[h]
    for fn, col, nm in spec:
        u = C.unit(fn)
        k = u["key"][["date", "ticker"]].copy()
        k["date"] = pd.to_datetime(k["date"])
        k["v"] = C.as_ln(u["series"][col])
        m = key[["date", "ticker"]].merge(k, on=["date", "ticker"], how="left", validate="one_to_one")
        out[nm] = m["v"].to_numpy()
    return out


def other_h(h_src: int, key: pd.DataFrame, what: str = "core") -> np.ndarray:
    """ln F другого горизонта, выпущенный в тот же день d (соединение по (date, ticker), не по t⁺)."""
    if what == "core":
        s = core(h_src)[["date", "ticker", "lk"]].rename(columns={"lk": "v"})
    else:
        hy = {1: ("T4C8H1.unit_h1_O.pkl", "F"), 5: ("T4C8H5.unit_h5_O.pkl", "F")}[h_src]
        u = C.unit(hy[0])
        s = u["key"][["date", "ticker"]].copy()
        s["date"] = pd.to_datetime(s["date"])
        s["v"] = C.as_ln(u["series"][hy[1]])
    m = key[["date", "ticker"]].merge(s, on=["date", "ticker"], how="left", validate="one_to_one")
    return m["v"].to_numpy()
