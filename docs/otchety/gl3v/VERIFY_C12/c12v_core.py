"""VERIFY_C12: ядро проверки C12 (свой код; пакеты models_v2/gl3v/t4c12, t4c10, t4c9, t4c7 не импортируются).
Из VERIFY_C10/C9/C8 (код прежних независимых проверяющих) берётся: v10_core (признаки, годовой проход R, блоки), v10_run_lib (DM+SE, R1), C9 (метрики, блочная перестановка).
Новое здесь: l5, монотонные ограничения, контроли, F5s, HS22s/ss, (42) по карточке.
Данные >= 2026-03-02 не читаются (панель режется в v10_core по END=2025-12-31).
"""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("V10_THREADS", "2")
ROOT = Path("/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v")
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/VERIFY_C10"))
import pickle  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v10_core as C  # noqa: E402
import v10_run_lib as RL  # noqa: E402

C9 = C.C9
T4 = C.T4
DEV_END = pd.Timestamp("2021-12-31")
LGB = C.GBM_P
MB_COLS = ["rn1", "rn5", "rn22", "vol22", "vol250", "neg_sh"]
MB_SIGN = [-1, -1, -1, 1, 1, 1]          # карточка разд. 2 Г3: знаки объявлены карточкой


def load_unit(name):
    o = pickle.loads((T4 / name).read_bytes())
    return o["u"] if "u" in o else o


def p5_for(key):
    """ln P5½(d) на строках key: единица C8 h5 по (date, ticker), где строки нет — столбец lnf full-ряда C8 h5 (даты <= 2021-12-31)."""
    u = load_unit("T4C8H5.unit_h5_O.pkl")
    k5 = u["key"][["date", "ticker"]].copy()
    k5["date"] = pd.to_datetime(k5["date"])
    v, ok = C9.join_by_date(key, k5.assign(tp=0), u["series"]["F"], np.nan)
    f = pd.read_parquet(T4 / "T4C8H5.F.full_h5.parquet", columns=["date", "ticker", "lnf"])
    f["date"] = pd.to_datetime(f["date"])
    f = f[f["date"] <= DEV_END]
    m = key[["date", "ticker"]].merge(f, on=["date", "ticker"], how="left", validate="one_to_one")["lnf"].to_numpy(float)
    both = ok & ~np.isnan(m)
    same = bool(np.array_equal(C9.bits(v[both]), C9.bits(m[both])))
    return np.where(ok, v, m), ok, same, int(both.sum())


def frame1():
    fr = C.frame("dev")
    p5, ok, same, nb = p5_for(fr["key"])
    fr["p5"], fr["l5"] = p5, p5 - fr["b0"]
    fr["n_fill"], fr["same_overlap"], fr["n_overlap"] = int((~ok).sum()), same, nb
    cols = fr["cols"]
    fr["x13"] = fr["X"][:, [cols.index(c) for c in C.HG_COLS]]
    fr["xmb"] = fr["X"][:, [cols.index(c) for c in MB_COLS]]
    return fr


def frame1_full():
    """Кадр h1 full (C10 `frame('full')`); P5½(d) — столбец lnf full-ряда C8 h5 по (date, ticker); строки без него — NaN (деревья LightGBM читают пропуск как отсутствие)."""
    fr = C.frame("full")
    f = pd.read_parquet(T4 / "T4C8H5.F.full_h5.parquet", columns=["date", "ticker", "lnf"])
    f["date"] = pd.to_datetime(f["date"])
    m = fr["key"][["date", "ticker"]].merge(f, on=["date", "ticker"], how="left", validate="one_to_one")
    fr["p5"] = m["lnf"].to_numpy(float)
    fr["l5"] = fr["p5"] - fr["b0"]
    fr["n_fill"] = int(np.isnan(fr["l5"]).sum())
    fr["x13"] = fr["X"][:, [fr["cols"].index(c) for c in C.HG_COLS]]
    return fr


def run_walk(fr, X, mono=None):
    p = dict(LGB) if mono is None else dict(LGB) | {"monotone_constraints": list(mono)}
    return C.walk_g(fr, fr["b0"], X, "gbm", params=p)


def past_mean(x, tk, d, win=252, minp=60):
    out = np.full(len(x), np.nan)
    for t in np.unique(tk):
        i = np.flatnonzero(tk == t)
        i = i[np.argsort(d[i], kind="stable")]
        out[i] = pd.Series(np.asarray(x, float)[i]).shift(1).rolling(win, min_periods=minp).mean().to_numpy()
    return out
