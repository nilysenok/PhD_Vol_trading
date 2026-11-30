"""C13 диагностики (arhitektor, лист Р8-ARHX, Ж-324 п. 5–6): кадры h5 и h22 «гибрид, его компоненты, HAR-C, GRU/LSTM» и панель состояний.

Только чтение сохранённых рядов; пишет только stdout. Окна: dev — t⁺ ≤ 2021-12-31 (выбор, (70)); W22 — t⁺ ≥ 2022-01-01 и дата ≤ 2025-12-31
(описание, (127), не выбор); full — даты 2017–2025 (сверка с FIX). Строки с датой > 2025-12-31 отбрасываются при чтении (фильтр parquet);
цели t⁺ доходят до 2026-02-27 (граница панели `data.CUT`), отложенная выборка (≥ 2026-03-02) не читается — сторож ниже.
Числа — «потолок / просмотр»: y видна.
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

G = ROOT / "data/regen/gl3v"
DEV_END, W_START, LAST = pd.Timestamp("2021-12-31"), pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31")
LOCK = pd.Timestamp("2026-03-02")
qlike, m17, dm = C.qlike, C.m17, C.dm


def _guard(d: pd.DataFrame, who: str) -> pd.DataFrame:
    if pd.to_datetime(d["date"]).max() > LAST:
        raise SystemExit(f"{who}: дата > {LAST.date()}")
    if "tp" in d and pd.to_datetime(d["tp"]).max() >= LOCK:
        raise SystemExit(f"{who}: t⁺ в отложенной выборке")
    return d


def rd(rel: str, cols: list | None = None) -> pd.DataFrame:
    d = pd.read_parquet(G / rel, columns=cols, filters=[("date", "<=", LAST)])
    d["date"] = pd.to_datetime(d["date"])
    if "tp" in d:
        d["tp"] = pd.to_datetime(d["tp"])
    return _guard(d, rel)


def _kal(model: str, h: int, kl: str = "KL1") -> pd.DataFrame:
    d = rd(f"KAL/KAL.{model}.{kl}.full.h{h}.parquet", ["date", "ticker", "rv", "f_s0", "c_s0"])
    return d.assign(lf=np.log(d["f_s0"]), lraw=np.log(d["f_s0"] / d["c_s0"]))[["date", "ticker", "lf", "lraw", "rv"]]


def _join(key: pd.DataFrame, d: pd.DataFrame, cols: dict, who: str, rv: bool = True, nan_ok: int = 0) -> None:
    m = key[["date", "ticker"]].merge(d, on=["date", "ticker"], how="left", validate="one_to_one")
    for src, dst in cols.items():
        v = m[src].to_numpy(float)
        if np.isnan(v).sum() > nan_ok:
            raise SystemExit(f"{who}: нет {int(np.isnan(v).sum())} строк ключа ({src})")
        key[dst] = v
    if rv and "rv" in m and not np.allclose(m["rv"].to_numpy(float), key["y"].to_numpy(float), rtol=1e-9):
        raise SystemExit(f"{who}: факт ≠ y ключа")


def frame(h: int) -> pd.DataFrame:
    """Ключ действующего F (date, ticker, tp, y) по full-файлу C9 (2017–2025) и ln F рядов (столбцы ниже)."""
    if h == 5:
        k = rd("T4/T4C9H5.F.full_h5.parquet").rename(columns={"lnf": "F5c", "lb0": "P5", "lhh": "HHd"})
        c8 = rd("T4/T4C8H5.F.full_h5.parquet", ["date", "ticker", "lnf", "lf0", "ll"])
        _join(k, c8, {"lnf": "P5c8", "lf0": "F0", "ll": "L"}, "C8 h5", rv=False)
        if np.abs(k["P5c8"] - k["P5"]).max() > 1e-12:
            raise SystemExit("P5½ C8 ≠ B0 C9")
        for mdl, nm in (("HARC", "HARC"), ("GRU", "GRU"), ("LSTM", "LSTM")):
            _join(k, _kal(mdl, 5), {"lf": nm, "lraw": nm + "raw"}, f"KAL {mdl} h5")
        g1 = rd("T4/T4C10H1.F.full_h1.parquet", ["date", "ticker", "lnf"])
        _join(k, g1, {"lnf": "HGd"}, "HG(d)", rv=False, nan_ok=4)  # 4 строки последних дат: у h1 нет пары (справочный ряд)
    elif h == 22:
        k = rd("T4/T4C9H22.F.full_h22.parquet").rename(columns={"lnf": "HS22", "lb0": "M22", "lp5": "P5d"})
        fr = c7in.frame(22, "full")
        fr = fr[fr["date"] <= LAST]
        _join(k, fr.rename(columns={"y": "rv"})[["date", "ticker", "lk", "lx", "ll", "rv"]], {"lk": "HARC22", "lx": "X", "ll": "L"}, "C7 h22")
        for mdl, nm in (("GRU", "GRU"), ("LSTM", "LSTM")):
            _join(k, _kal(mdl, 22), {"lf": nm, "lraw": nm + "raw"}, f"KAL {mdl} h22")
        f5 = rd("T4/T4C9H5.F.full_h5.parquet", ["date", "ticker", "lnf"])
        _join(k, f5, {"lnf": "F5cd"}, "F5c(d)", rv=False, nan_ok=4)  # последние даты: у h5 нет пары
        hc = _kal("HARC", 5)
        _join(k, hc, {"lf": "HARC5d"}, "HAR-C h5(d)", rv=False, nan_ok=4)
    else:
        raise ValueError(h)
    k = k.sort_values(["date", "ticker"]).reset_index(drop=True)
    k = k[k["date"].dt.year >= 2017].reset_index(drop=True)
    return _guard(k, f"кадр h{h}")


def windows(k: pd.DataFrame) -> dict:
    return {"dev": (k["tp"] <= DEV_END).to_numpy(), "W22": ((k["tp"] >= W_START) & (k["date"] <= LAST)).to_numpy(),
            "full": (k["date"] <= LAST).to_numpy()}


def panel() -> pd.DataFrame:
    """Состояния дня d (известны на закрытии d): rv, bv, jump, rv_IMOEX, rv_RVI; даты ≤ 2025-12-31."""
    cols = ["date", "ticker", "rv", "bv", "jump", "rv_IMOEX", "rv_RVI", "close"]
    p = pd.read_parquet(data.FEATURES_DISS, columns=cols, filters=[("date", "<=", LAST)])
    p["date"] = pd.to_datetime(p["date"])
    p = p[p["ticker"].isin(data.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    return _guard(p, "панель")


def states(p: pd.DataFrame) -> pd.DataFrame:
    """PIT-состояния по строкам бумаги (окна кончаются днём d): ln C окон 1/5/22/66/250, доля скачков 22, уровень σ к долгому, рынок."""
    g = p.groupby("ticker", sort=False)
    rv = p["rv"].where(p["rv"] > 0).groupby(p["ticker"], sort=False).ffill()
    J = p["jump"].fillna(0.0)
    Cc = (rv - J).clip(lower=1e-10)
    out = p[["date", "ticker"]].copy()
    for w in (1, 5, 22, 66, 250):
        out[f"lC{w}"] = np.log(Cc.groupby(p["ticker"], sort=False).transform(lambda x: x.rolling(w, min_periods=w).mean()))
        out[f"lR{w}"] = np.log(rv.groupby(p["ticker"], sort=False).transform(lambda x: x.rolling(w, min_periods=w).mean()))
    js = J.groupby(p["ticker"], sort=False).transform(lambda x: x.rolling(22).sum())
    rs = rv.groupby(p["ticker"], sort=False).transform(lambda x: x.rolling(22).sum())
    out["jsh22"] = js / rs
    out["jd"] = (J / rv).fillna(0.0)
    out["spike"] = (rv > 2 * rv.groupby(p["ticker"], sort=False).transform(lambda x: x.rolling(22).mean())).astype(int)
    lp = np.log(p["close"])
    out["r5"] = lp - g["close"].transform(lambda x: np.log(x).shift(5))
    out["r22"] = lp - g["close"].transform(lambda x: np.log(x).shift(22))
    # рынок: среднее по бумагам ln C дня d (все 17 известны на закрытии d), индекс IMOEX, RVI
    mk = out.groupby("date")[["lC1", "lC5", "lC22"]].mean().add_prefix("mk_")
    out = out.merge(mk, left_on="date", right_index=True, how="left")
    im = p.groupby("date")[["rv_IMOEX", "rv_RVI"]].first()
    im = im.assign(lIM1=np.log(im["rv_IMOEX"].where(im["rv_IMOEX"] > 0)), lRVI=np.log(im["rv_RVI"].where(im["rv_RVI"] > 0)))
    im["lIM22"] = np.log(im["rv_IMOEX"].where(im["rv_IMOEX"] > 0).rolling(22, min_periods=15).mean())
    out = out.merge(im[["lIM1", "lIM22", "lRVI"]], left_on="date", right_index=True, how="left")
    # уровень σ бумаги к своему прошлому: терциль lR22 по строго прошлым строкам (≥ 250)
    def terc(x):
        v = x.to_numpy()
        o = np.full(len(v), 1)
        for i in range(250, len(v)):
            past = v[:i][np.isfinite(v[:i])]
            if len(past) >= 250 and np.isfinite(v[i]):
                q1, q2 = np.quantile(past, [1 / 3, 2 / 3])
                o[i] = 0 if v[i] <= q1 else (2 if v[i] > q2 else 1)
        return pd.Series(o, index=x.index)
    out["sig3"] = out.groupby("ticker", sort=False)["lR22"].transform(terc)
    mkd = out.groupby("date")["mk_lC22"].first()
    mkq = pd.Series(np.nan, index=mkd.index)
    vals = mkd.to_numpy()
    for i in range(250, len(vals)):
        mkq.iloc[i] = (vals[:i] < vals[i]).mean()
    out = out.merge(mkq.rename("mk_pct"), left_on="date", right_index=True, how="left")
    return out


def attach(k: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    m = k.merge(s, on=["date", "ticker"], how="left", validate="one_to_one")
    if len(m) != len(k):
        raise SystemExit("состояния: ключ")
    return m


def pct(a, b) -> float:
    return round(100 * (1 - a / b), 2)


def oracle_w(key, y, la, lb, mask, grid=np.linspace(0, 1, 101)) -> tuple:
    """w* = argmin М17((1−w) lb + w la) на маске; возвращает (w*, М17(w*), М17(0))."""
    best = (0.0, m17(key, qlike(y, lb), mask), None)
    base = best[1]
    for w in grid:
        v = m17(key, qlike(y, (1 - w) * lb + w * la), mask)
        if v < best[1]:
            best = (float(w), v, None)
    return best[0], best[1], base
