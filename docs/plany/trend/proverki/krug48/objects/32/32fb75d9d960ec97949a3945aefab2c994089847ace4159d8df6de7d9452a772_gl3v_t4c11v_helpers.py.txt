"""Р7-K11V: синтетический кадр h22 цикла C11 (угол В1) для тестов — те же поля, что у `kadr11.frame`. Боевых файлов не читает и ничего не пишет."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c11v import kadr11 as K
from models_v2.gl3v.t4c9 import stupeni as ST


def make_frame(nt: int = 17, seed: int = 3, start="2017-01-02", end="2021-12-30", w: float = 0.0, info: float = 1.0, noise: float = 0.3) -> dict:
    """Латентная ln RV — AR(1); y = RV дня t⁺ = d + 22 = exp(lat + шум). m22 — медленная оценка; p5 = lat(d) + info·сигнал; w — доля ℓ5 в истинном ln-ожидании (ȳ ∝ exp(m22 + w·ℓ5))."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(start, end)
    n = len(cal)
    h = 22
    panel, parts = [], []
    for t in range(nt):
        lat = np.zeros(n)
        for i in range(1, n):
            lat[i] = 0.97 * lat[i - 1] + rng.normal(0, 0.1)
        lat = lat - 8.0
        sig = np.zeros(n)                                                       # устойчивый сигнал (AR(1) 0,95, sd ≈ 1): соседние дни окна ȳ₁₀ несут тот же ℓ5
        e = rng.normal(size=n) * np.sqrt(1 - 0.95 ** 2)
        for i in range(1, n):
            sig[i] = 0.95 * sig[i - 1] + e[i]
        m22 = lat + rng.normal(0, 0.05, n) - 0.15
        p5 = m22 + info * (0.5 * sig)
        l5 = p5 - m22
        rv = np.full(n, np.exp(-8.0))
        rv[h:] = np.exp(m22[:-h] + w * l5[:-h] + rng.normal(0, noise, n - h))       # RV дня j зависит от входов строки d = j − 22 (известный ответ для κ)
        panel.append(pd.DataFrame({"date": cal, "ticker": f"T{t:02d}", "rv": rv}))
        idx = np.arange(n - h)
        parts.append(pd.DataFrame({"date": cal[idx], "ticker": f"T{t:02d}", "tp": cal[idx + h], "y": rv[idx + h], "m22": m22[idx], "p5": p5[idx]}))
    df = pd.concat(parts).sort_values(["date", "ticker"]).reset_index(drop=True)
    pan = pd.concat(panel).sort_values(["ticker", "date"]).reset_index(drop=True)
    return frame_from(df, pan)


def frame_from(df: pd.DataFrame, pan: pd.DataFrame) -> dict:
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    key = df[["date", "ticker", "y", "tp"]].copy()
    fr = dict(h=22, scope="dev", key=key, tk=pd.factorize(df["ticker"], sort=True)[0], d=ns(df["date"]), tp=ns(df["tp"]), y=df["y"].to_numpy(float), m22=df["m22"].to_numpy(float),
              p5=df["p5"].to_numpy(float), n_in=len(df))
    fr["b0"] = ST.hs22({"b0": fr["m22"], "p5": fr["p5"]})
    fr["l5"] = fr["p5"] - fr["m22"]
    fr["yb"], fr["close"] = K.cleaned_target(pan, key.rename(columns={"tp": "tp"}))
    return fr


def bits(a) -> np.ndarray:
    return np.asarray(a, float).view(np.int64)
