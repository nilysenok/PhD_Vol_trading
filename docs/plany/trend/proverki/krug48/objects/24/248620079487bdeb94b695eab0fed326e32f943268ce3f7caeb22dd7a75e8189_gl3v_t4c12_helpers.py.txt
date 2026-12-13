"""Р7-C12: синтетические кадры цикла 12 для тестов (17 бумаг × сессии 2016–2021, известный ответ). Боевых файлов не читает и ничего не пишет."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c10 import feat10 as FE, walk10 as WK10
from models_v2.gl3v.t4c9 import stupeni as ST


def frame1(nt: int = 17, seed: int = 4, start="2016-01-04", end="2021-12-30", sig: float = 0.35, l5_sig: float = 0.4) -> dict:
    """Кадр h1: ln y = ln HH½ + sig·x_a + l5_sig·ℓ5 + шум (ℓ5 — отдельный вход). hg — боевой путь `walk10` на 13 признаках (B0 = HG)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(start, end)
    n, parts, xs = len(cal), [], []
    for t in range(nt):
        lat = np.zeros(n)
        for i in range(1, n):
            lat[i] = 0.96 * lat[i - 1] + rng.normal(0, 0.1)
        lat = lat - 8.0 + 0.1 * t
        idx = np.arange(n - 1)
        x = rng.normal(size=(len(idx), 13))
        l5 = rng.normal(size=len(idx))
        b0 = lat[idx] + rng.normal(0, 0.1, len(idx))
        ly = b0 + sig * x[:, 0] + l5_sig * l5 + rng.normal(0, 0.25, len(idx))
        parts.append(pd.DataFrame({"date": cal[idx], "ticker": f"T{t:02d}", "tp": cal[idx + 1], "y": np.exp(ly), "b0": b0, "l5": l5}))
        xs.append(x)
    df = pd.concat(parts, ignore_index=True)
    X = np.vstack(xs)
    o = np.lexsort((df["ticker"].to_numpy(), df["date"].to_numpy()))
    df, X = df.iloc[o].reset_index(drop=True), X[o]
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    fr = dict(h=1, scope="dev", key=df[["date", "ticker", "y", "tp"]].copy(), tk=pd.factorize(df["ticker"], sort=True)[0], d=ns(df["date"]), tp=ns(df["tp"]), y=df["y"].to_numpy(float),
              b0=df["b0"].to_numpy(float), x13=X, l5=df["l5"].to_numpy(float), n_in=len(df), n_fill=0, cols=list(FE.INT_COLS))
    fr["f2f"] = fr["b0"] + 0.01
    fr["hg"] = WK10.walk_g(fr["d"], fr["tp"], fr["tk"], fr["y"], fr["b0"], fr["x13"], 1, "gbm", range(2017, 2022))[0]
    return fr


def frame5(nt: int = 17, seed: int = 6, h: int = 5) -> dict:
    """Кадр h5 (поля `kadr12.frame5`): P5½ = ½ ln F⁰ + ½ ln L[R2]; B0 = F5c; L[S4.S1] задан отдельно (l4)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2016-01-04", "2021-12-30")
    n, parts = len(cal), []
    for t in range(nt):
        lat = np.cumsum(rng.normal(0, 0.05, n)) - 8.0
        idx = np.arange(n - h)
        d = pd.DataFrame({"date": cal[idx], "ticker": f"T{t:02d}", "tp": cal[idx + h], "y": np.exp(lat[idx + h] + rng.normal(0, 0.3, len(idx))),
                          "f0": lat[idx] + rng.normal(0, 0.1, len(idx)), "lr2": lat[idx] + rng.normal(0, 0.1, len(idx)), "l4": lat[idx] + rng.normal(0, 0.1, len(idx)),
                          "hh": lat[idx] + rng.normal(0, 0.1, len(idx))})
        parts.append(d)
    df = pd.concat(parts, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    fr = dict(h=h, scope="dev", key=df[["date", "ticker", "y", "tp"]].copy(), tk=pd.factorize(df["ticker"], sort=True)[0], d=ns(df["date"]), tp=ns(df["tp"]), y=df["y"].to_numpy(float), n_in=len(df))
    for c in ("f0", "lr2", "l4", "hh"):
        fr[c] = df[c].to_numpy(float)
    fr["p5"] = 0.5 * (fr["f0"] + fr["lr2"])
    fr["b0"] = ST.f5c(fr["p5"], fr["hh"])
    return fr


def frame22(nt: int = 17, seed: int = 8) -> dict:
    """Кадр h22: M22 = ½ ln X[K3] + ½ ln L[F3]; B0 = HS22; X[Kc] и P5½s заданы отдельно."""
    fr = frame5(nt, seed, 22)
    rng = np.random.default_rng(seed + 1)
    n = len(fr["y"])
    fr["xk3"], fr["lf3"], fr["xkc"] = (np.log(fr["y"]) + rng.normal(0, 0.4, n) for _ in range(3))
    fr["p5"] = fr["hh"] + rng.normal(0, 0.05, n)
    fr["p5s"] = fr["p5"] + rng.normal(0, 0.02, n)
    fr["m22"] = 0.5 * (fr["xk3"] + fr["lf3"])
    fr["h"] = 22
    fr["b0"] = ST.hs22({"b0": fr["m22"], "p5": fr["p5"]})
    return fr
