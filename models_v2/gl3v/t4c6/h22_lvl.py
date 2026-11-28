"""Р5-C6H22: ступень ZY и контроли ZYpool, CL (карточка `C6_CARD_h22.md`, ступень S1; решения — `GATES_H22.md`).

Наблюдение RV — (бумага, t, y). `rv_obs` берёт их из кадра (уникальные (бумага, t⁺, y)) и, до первого t⁺ кадра, из истории `hist`.
- `level_own` — Ȳ_{i,d}: арифметическое среднее y наблюдений бумаги с t ≤ d (закрытая пара t⁺ ≤ d); меньше MIN_Y — NaN;
- `level_pool` — ZYpool: то же по всем бумагам пула, на строках, где определён свой Ȳ;
- `zy_walk` — ln F = (1 − w)·ln F⁰ + w·ln Ȳ, w ∈ [0, 1] по QLIKE закрытых пар шага; меньше MIN_POOL сессий — w = 0 (вход побитно);
- `cl_walk` — CL: ln F⁰ + ln c, c — КЛ3 по пулу (`kal.pit`), только уровень.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import pit as KP
from models_v2.gl3v.t4 import c1_fit as F, c1_stage as S
from models_v2.gl3v.t4c5 import h22_core as C

MIN_Y, MIN_POOL = 500, S.MIN_POOL


def rv_obs(fr, hist: pd.DataFrame | None = None) -> pd.DataFrame:
    """Наблюдения (ticker, t, y) по возрастанию (ticker, t). Кадр приоритетнее истории; история — только t < min t⁺ кадра. Дубль или y ≤ 0 — отказ."""
    o = fr[["ticker", "tp", "y"]].drop_duplicates().rename(columns={"tp": "t"})  # одна (бумага, t) с разными y — отказ ниже
    if hist is not None and len(hist):
        h = hist[["ticker", "t", "y"]]
        o = pd.concat([h[h["t"] < fr["tp"].min()], o], ignore_index=True)
    if o.duplicated(["ticker", "t"]).any() or not (np.isfinite(o["y"].to_numpy(float)) & (o["y"].to_numpy(float) > 0)).all():
        raise ValueError("наблюдения RV: дубль (бумага, t) или y не положительный конечный")
    return o.sort_values(["ticker", "t"]).reset_index(drop=True)


def _mean_upto(t: np.ndarray, y: np.ndarray, d: np.ndarray, min_n: int) -> np.ndarray:
    """Среднее y наблюдений с t ≤ d (t по возрастанию); меньше min_n — NaN."""
    n = np.searchsorted(t, d, side="right")
    cs = np.r_[0.0, np.cumsum(y)]
    return np.where(n >= min_n, cs[n] / np.maximum(n, 1), np.nan)


def level_own(fr, obs: pd.DataFrame) -> np.ndarray:
    """Ȳ_{i,d} по строкам кадра (шкала RV, не ln)."""
    out, d = np.full(len(fr), np.nan), fr["date"].to_numpy("datetime64[ns]")
    for tk, ix in fr.groupby("ticker").indices.items():
        g = obs[obs["ticker"] == tk]
        out[ix] = _mean_upto(g["t"].to_numpy("datetime64[ns]"), g["y"].to_numpy(float), d[ix], MIN_Y)
    return out


def level_pool(fr, obs: pd.DataFrame, own: np.ndarray) -> np.ndarray:
    """ZYpool: среднее y всех наблюдений пула с t ≤ d; NaN там, где NaN у Ȳ бумаги (сравнение на одних строках)."""
    g = obs.sort_values("t", kind="stable")
    m = _mean_upto(g["t"].to_numpy("datetime64[ns]"), g["y"].to_numpy(float), fr["date"].to_numpy("datetime64[ns]"), 1)
    return np.where(np.isfinite(own), m, np.nan)


def _ln(v: np.ndarray) -> np.ndarray:
    return np.log(v)  # v — среднее RV > 0 или NaN


def zy_walk(fr, steps, lf: np.ndarray, level: np.ndarray):
    """ZY / ZYpool (level — Ȳ или пул Ȳ в шкале RV). -> (ln F, журнал с w по месяцам)."""
    y, ly = fr["y"].to_numpy(float), _ln(level)
    ok = np.isfinite(ly)

    def fn(tr, te):
        trm = C.closed(fr, tr, te)
        trm = trm[ok[trm]]
        w = 0.0 if S.nses(fr, trm) < MIN_POOL else F.fit_pi(y[trm], lf[trm], ly[trm])
        use = ok[te] & (w > 0.0)
        return np.where(use, (1.0 - w) * lf[te] + w * np.where(ok[te], ly[te], 0.0), lf[te]), {"w": w}
    return S.walk(fr, steps, fn)


def cl_walk(fr, lf: np.ndarray) -> np.ndarray:
    """CL: ln F = ln F⁰ + ln c, c — КЛ3 по закрытым парам пула кадра (t⁺ ≤ d, ≥ 60 пар, иначе c = 1)."""
    df = pd.DataFrame({"date": fr["date"].to_numpy(), "ticker": fr["ticker"].to_numpy(), "rv": fr["y"].to_numpy(float),
                       "f": np.exp(lf), "tp": fr["tp"].to_numpy()})
    return lf + np.log(KP.factor(df, "KL3"))
