"""C11-B (arhitektor, Р7-ARH-B, толкования (70), (71)): общий кадр h5 — dev для выбора и расчёта потолков, full — только агрегаты «просмотр».

Только чтение замороженных рядов C7/C8/C9 (единицы dev и full-файлы) и дневной панели RV (для PIT-признаков: значения дат ≤ d).
Ничего не пишет, кроме stdout. Отложенная выборка (даты ≥ 2026-03-02) не читается: панель режется по 2025-12-31,
full-ряды кончаются 2025-12-30 (t⁺ ≤ 2026-01-12); сторож ниже отказывает при иной границе.

Столбцы кадра: date, ticker, tp, y (RV дня t⁺ = d + 5 сессий), lf0 (HAR-C + КЛ1), ll (LightGBM T3S2.R2 + КЛ1, ср. ln по зёрнам),
p5 (P5½ = ½(lf0 + ll)), anc (C7 ANC), hh (HH½ гибрида h1 того же d), f5c (C9 F5c), lx (XGBoost T2U.Kv.r2 + КЛ1; dev и full).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import pickle  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C9/diag"))
import c9_common as C  # noqa: E402

T4 = ROOT / "data/regen/gl3v/T4"
KAL = ROOT / "data/regen/gl3v/KAL"
PANEL = ROOT / "moex_volatility/data/features/features_all.parquet"
DEV_END = pd.Timestamp("2021-12-31")
FULL_END = pd.Timestamp("2025-12-31")
HOLD = pd.Timestamp("2026-03-02")
qlike, m17, dm, row, shift_sessions, fmt, HEAD = C.qlike, C.m17, C.dm, C.row, C.shift_sessions, C.fmt, C.HEAD


def _u(fn):
    o = pickle.load(open(T4 / fn, "rb"))
    u = o.get("u", o)
    k = u["key"][["date", "ticker", "y", "tp"]].copy()
    k["date"], k["tp"] = pd.to_datetime(k["date"]), pd.to_datetime(k["tp"])
    return u, k


def _ln(v):
    return C.as_ln(np.asarray(v, float))


def _guard(d, end):
    if d["date"].max() > end or (end == DEV_END and d["tp"].max() > DEV_END) or d["tp"].max() >= HOLD:
        raise SystemExit(f"сторож: кадр выходит за {end.date()} (или t⁺ ≥ {HOLD.date()})")


def dev() -> pd.DataFrame:
    u8, k = _u("T4C8H5.unit_h5_O.pkl")
    u7, k7 = _u("T4C7H5.unit_h5_O.pkl")
    u9, k9 = _u("T4C9H5.unit_h5_O.pkl")
    for kk in (k7, k9):
        if not (kk[["date", "ticker"]].values == k[["date", "ticker"]].values).all():
            raise SystemExit("ключи единиц C7/C8/C9 h5 не совпали")
    d = k.copy()
    d["lf0"], d["ll"], d["lx"] = _ln(u8["col"]["lf0"]), _ln(u8["col"]["ll"]), _ln(u8["col"]["lx"])
    d["p5"] = _ln(u8["series"]["F"])
    d["anc"] = _ln(u7["series"]["ANC"])
    d["f5c"] = _ln(u9["series"]["F5c"])
    d["hh"] = _ln(u9["col"]["hh"])
    if np.abs(d["p5"] - 0.5 * (d["lf0"] + d["ll"])).max() > 1e-12:
        raise SystemExit("P5½ ≠ ½(lf0 + ll) на dev")
    _guard(d, DEV_END)
    d["year"] = d["date"].dt.year
    return d.reset_index(drop=True)


def full() -> pd.DataFrame:
    """Full 2017–2025 — только для агрегатов «просмотр» (71); выбор по нему запрещён (70)."""
    a = pd.read_parquet(T4 / "T4C8H5.F.full_h5.parquet")
    b = pd.read_parquet(T4 / "T4C9H5.F.full_h5.parquet")
    for x in (a, b):
        x["date"], x["tp"] = pd.to_datetime(x["date"]), pd.to_datetime(x["tp"])
    a = a.sort_values(["date", "ticker"]).reset_index(drop=True)
    b = b.sort_values(["date", "ticker"]).reset_index(drop=True)
    if not (a[["date", "ticker"]].values == b[["date", "ticker"]].values).all():
        raise SystemExit("ключи full C8/C9 не совпали")
    d = a[["date", "ticker", "tp", "y"]].copy()
    d["lf0"], d["ll"], d["p5"], d["anc"] = a["lf0"].to_numpy(), a["ll"].to_numpy(), a["lnf"].to_numpy(), a["lanc"].to_numpy()
    d["f5c"], d["hh"] = b["lnf"].to_numpy(), b["lhh"].to_numpy()
    x = pd.read_parquet(KAL / "KAL.XGBU.KL1.full.h5.parquet")
    x["date"] = pd.to_datetime(x["date"])
    sc = sorted(c for c in x.columns if c.startswith("f_s") and c[3:].isdigit())
    x["lx"] = np.log(x[sc].to_numpy(float)).mean(axis=1)
    d = d.merge(x[["date", "ticker", "lx"]], on=["date", "ticker"], how="left", validate="one_to_one")
    _guard(d, FULL_END)
    d["year"] = d["date"].dt.year
    return d.reset_index(drop=True)


def rv_panel(end: pd.Timestamp) -> pd.DataFrame:
    """Дневная RV панели (date, ticker, rv), даты ≤ end (dev — 2021-12-31, full — 2025-12-31). Для PIT-признаков дня d."""
    p = pd.read_parquet(PANEL, columns=["date", "ticker", "rv"], filters=[("date", "<=", end)])
    p["date"] = pd.to_datetime(p["date"])
    if p["date"].max() > end:
        raise SystemExit("панель за границей")
    return p.sort_values(["ticker", "date"]).reset_index(drop=True)


def m17v(d: pd.DataFrame, lf, mask=None) -> float:
    return m17(d, qlike(d["y"].to_numpy(), np.asarray(lf, float)), mask)


def by_year(d: pd.DataFrame, lf) -> dict:
    yr = d["year"].to_numpy()
    return {int(y): round(m17v(d, lf, yr == y), 4) for y in sorted(set(yr))}
