"""Общие функции диагностики листа В19-SV22: чтение только dev (date ≤ 2021-11-30, t⁺ ≤ 2021-12-31), отказ в коде, метрика М17, PIT-линейные оценки.

Ничего не обучает (бустинга нет). Читает: ряды dev этой копии (h22m, h22bag) и data-root gl3v (T3, UPR8 — только dev-файлы), панель через
`lgbm_h22n.panel.build_matrix` (фильтр даты при чтении parquet). Пути с full / _add_ / vorota / itog / srav / fwd / OTL — отказ.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm"
R = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v"
CUT_D, CUT_T = pd.Timestamp("2021-11-30"), pd.Timestamp("2021-12-31")
BAN = ("full", "_add_", "vorota", "itog", "srav", "fwd", "otl", "protokol_otlozh", ".env", "test_locked")
EPS = 1e-10
MIN_FIT = 1000  # месяц без стольких закрытых пар не прогнозируется
READ: list = []

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def guard_path(p: str) -> str:
    low = os.path.basename(p).lower() + "|" + p.lower().replace(ROOT.lower(), "").replace(R.lower(), "")
    for b in BAN:
        if b in low:
            raise SystemExit(f"отказ: запрещённый путь {p} ({b})")
    if not os.path.exists(p):
        raise SystemExit(f"отказ: нет входа {p}")
    READ.append(p)
    return p


def read_f(p: str, cols=("date", "ticker", "f")) -> pd.DataFrame:
    """Ряд прогноза: только date, ticker, f; строки date ≤ 2021-11-30 — фильтр при чтении."""
    t = ds.dataset(guard_path(p)).to_table(columns=list(cols), filter=ds.field("date") <= CUT_D.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    if t["date"].max() > CUT_D:
        raise SystemExit(f"отказ: {p}: дата позже {CUT_D.date()}")
    return t


def ql(y, f) -> np.ndarray:
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def m17(D: pd.DataFrame, f, mask=None) -> float:
    q = pd.Series(ql(D["rv"].to_numpy(), f), index=D.index)
    if mask is not None:
        q = q[np.asarray(mask)]
    return float(q.groupby(D.loc[q.index, "ticker"]).mean().mean())


def eff(base: float, cand: float) -> float:
    """Эффект, %: плюс — кандидат лучше базы."""
    return 100.0 * (base - cand) / base


def align(D: pd.DataFrame, t: pd.DataFrame, col="f", allow_nan=False) -> np.ndarray:
    idx = pd.MultiIndex.from_frame(D[["date", "ticker"]])
    v = t.set_index(["date", "ticker"])[col].reindex(idx).to_numpy(float)
    if not allow_nan and not np.isfinite(v).all():
        raise SystemExit("отказ: ряд не покрывает кадр dev")
    return v


def geo(paths) -> pd.DataFrame:
    fr = [read_f(p) for p in paths]
    out = fr[0][["date", "ticker"]].copy()
    k = pd.MultiIndex.from_frame(out)
    out["f"] = np.exp(np.mean([np.log(x.set_index(["date", "ticker"])["f"].reindex(k).to_numpy(float)) for x in fr], axis=0))
    return out


def frame() -> pd.DataFrame:
    """Кадр dev = строки действующей ENS.K (date, ticker, rv цели, f); t⁺ ≤ 2021-12-31 — отказ иначе."""
    p = guard_path(f"{ROOT}/data/regen/gl3v_lgbm/h22m/H22-11.ENS.K.h22.dev.parquet")
    D = pd.read_parquet(p, columns=["date", "ticker", "rv", "f", "tpan"])
    D["date"], D["tpan"] = pd.to_datetime(D["date"]), pd.to_datetime(D["tpan"])
    if D["date"].max() > CUT_D or D["tpan"].max() > CUT_T or D["tpan"].isna().any():
        raise SystemExit("отказ: кадр ENS.K выходит за dev")
    return D.sort_values(["date", "ticker"]).reset_index(drop=True)


def series(D: pd.DataFrame) -> dict:
    T3, U8 = f"{R}/data/regen/gl3v/T3", f"{R}/data/regen/gl3v/UPR8"
    return {"ENSK": D["f"].to_numpy(float),
            "BAG": align(D, read_f(f"{ROOT}/data/regen/gl3v_lgbm/h22bag/BAG_ALL.h22.dev.parquet")),
            "F3": align(D, read_f(f"{T3}/T3c3.F3.h22.s0.parquet")),
            "MON": align(D, geo([f"{T3}/T3c11.M22.h22.s{s}.parquet" for s in (42, 43, 44)])),
            "Y1": align(D, geo([f"{T3}/T3c10H22.Y1.h22.s{s}.parquet" for s in (42, 43, 44)])),
            "H5": align(D, geo([f"{U8}/UPR8.LG5.GF175_dev_s{s}.parquet" for s in (42, 43, 44)]))}


def panel():
    """Пары h22 dev (t⁺ ≤ 2021-12-30) с признаками; ln-столбцы HAR и PIT-уровень g504 по RV до d−1 своей бумаги."""
    from models_v2.gl3v.lgbm_h22n import panel as PN
    pr, X, y, cols = PN.build_matrix(R)
    if pr["tp"].max() > CUT_T or pr["date"].max() > CUT_D:
        raise SystemExit("отказ: панель выходит за dev")
    READ.append("panel: lgbm_h22n.panel.build_matrix(R) (features_all + features_pit_v3, фильтр date ≤ 2021-12-31 при чтении)")
    pr = pr.copy()
    for c in ("rv_d", "rv_w", "rv_m", "rv_q"):
        pr["l_" + c] = np.log(pr[c].to_numpy(float) + EPS)
    pr["ly"] = np.log(pr["y"].to_numpy(float) + EPS)
    lrv = np.log(pr["rv"].to_numpy(float) + EPS)
    pr["lg504"] = pd.Series(lrv).groupby(pr["ticker"].to_numpy()).transform(lambda s: s.shift(1).rolling(504, min_periods=252).mean()).to_numpy()
    return pr, X, cols


def pit_lin(P: pd.DataFrame, ycol: str, xcols: list, start="2017-01-01", end="2021-11-30", offset=None) -> np.ndarray:
    """PIT-МНК, переоценка раз в месяц по закрытым парам (t⁺ < начала месяца), винзоризация 0,1 / 99,9 % обучения;
    прогноз ln F = прогноз + ln mean(exp(остаток)) обучения (QLIKE-оптимальный множитель). offset — столбец, прибавляемый к цели и прогнозу.
    Месяц, где закрытых пар меньше MIN_FIT, не прогнозируется (NaN)."""
    out = np.full(len(P), np.nan)
    ok = np.isfinite(P[xcols + [ycol]].to_numpy(float)).all(axis=1)
    if offset is not None:
        ok &= np.isfinite(P[offset].to_numpy(float))
    for ms in pd.date_range(start, end, freq="MS"):
        me = ms + pd.offsets.MonthEnd(0)
        tr = ok & (P["tp"] < ms).to_numpy()
        te = ok & (P["date"] >= ms).to_numpy() & (P["date"] <= me).to_numpy()
        if te.sum() == 0 or tr.sum() < MIN_FIT:
            continue
        Xt, yt = P.loc[tr, xcols].to_numpy(float), P.loc[tr, ycol].to_numpy(float)
        lo, hi = np.percentile(Xt, 0.1, axis=0), np.percentile(Xt, 99.9, axis=0)
        ylo, yhi = np.percentile(yt, [0.1, 99.9])
        A = np.column_stack([np.ones(tr.sum()), np.clip(Xt, lo, hi)])
        b = np.linalg.lstsq(A, np.clip(yt, ylo, yhi), rcond=None)[0]
        c = np.log(np.mean(np.exp(np.clip(yt - A @ b, -20, 20))))
        Ae = np.column_stack([np.ones(te.sum()), np.clip(P.loc[te, xcols].to_numpy(float), lo, hi)])
        out[te] = Ae @ b + c
    if offset is not None:
        out = out + P[offset].to_numpy(float)
    return out


def to_frame(D: pd.DataFrame, P: pd.DataFrame, lf: np.ndarray, allow_nan=False) -> np.ndarray:
    t = P[["date", "ticker"]].assign(f=np.exp(lf))
    return align(D, t, allow_nan=allow_nan)


def bag_files(member: str, Y: int, s: int, b: int) -> str:
    g = glob.glob(f"{ROOT}/data/regen/gl3v_lgbm/h22bag/{member}.y{Y}.s{s}.b{b:02d}.*.npy")
    if len(g) != 1:
        raise SystemExit(f"отказ: файл BAG {member} {Y} {s} {b}: найдено {len(g)}")
    return guard_path(g[0])
