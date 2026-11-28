"""Р5-T4C5: слой уровня Λ, отдельно от архитектуры (карточка C5_CARD_h1.md, разд. 4; толкование (78)).

Λ1 — функция `t1c8.c8_level` (вариант A1: c = exp(σ̂²/2), σ̂² — дисперсия e = ln(y/F) по 252 последним закрытым парам), отдельно по бумаге; своего определения нет.
Λ2c — условная часть Йенсена: множитель exp(½·(s²_i − s̄²)·n_i/(n_i + K)), s²_i — EWMA (полураспад 63 закрытые пары бумаги) квадрата (e − m̄), обрезанного по PIT-квантилю 0,99 пула;
m̄, s̄² — расширяющиеся среднее e и среднее обрезанного квадрата по закрытым парам пула; |½·(s² − s̄²)| ≤ ln 2; до 250 закрытых сессий пула множитель 1. Закрытая пара — t⁺ ≤ d (строки с t⁺ = d закрыты).
Λ2s (контроль) — s²_i берётся у другой бумаги: сдвиг на одну в отсортированном списке 17 бумаг (перестановка объявлена до счёта).
Слой применяется к ряду G = ln F последним; все оценки — по ошибкам того же ряда G. Ряд с уже включённой калибровкой (`calibrated`) Λ1 не получает.
Кадр: date, ticker, tp, y, lf (ln F ряда G); возврат — ln F слоя.
"""
from __future__ import annotations

import bisect

import numpy as np
import pandas as pd

from models_v2.gl3v.t1c8 import c8_level as L8

HALF, QUANT, K_SHRINK, MIN_SES, CAP = 63, 0.99, 250, 250, float(np.log(2.0))


def lam1(df: pd.DataFrame, calibrated: bool = False) -> np.ndarray:
    """ln F после Λ1 (A1 по бумаге); `calibrated` — ряд уже содержит КЛ: возвращается без изменений."""
    lf = df["lf"].to_numpy(float).copy()
    if calibrated:
        return lf
    for _, ix in df.groupby("ticker").indices.items():
        g = df.iloc[ix]
        d = pd.DataFrame({"date": g["date"], "ticker": g["ticker"], "rv": g["y"], "f": np.exp(g["lf"]), "tp": g["tp"]})
        lf[ix] = np.log(L8.apply(d, "var")["f"].to_numpy(float))
    return lf


def _mult(df: pd.DataFrame, own: bool) -> np.ndarray:
    """Множители Λ2c (own) или Λ2s (чужая бумага); развёртка по датам, на дате d учтены пары с t⁺ ≤ d."""
    y, lf = df["y"].to_numpy(float), df["lf"].to_numpy(float)
    e, tick = np.log(y / np.exp(lf)), df["ticker"].to_numpy()
    names = sorted(set(tick))
    owner = {t: names[i if own else (i + 1) % len(names)] for i, t in enumerate(names)}
    tp, d = df["tp"].to_numpy("datetime64[ns]"), df["date"].to_numpy("datetime64[ns]")
    order = np.lexsort((np.arange(len(df)), tp))
    a = 1.0 - 0.5 ** (1.0 / HALF)
    s2, n, hist, pool = {t: np.nan for t in names}, {t: 0 for t in names}, [], dict(n=0, sum=0.0, sq=0.0)
    out, ptr = np.ones(len(df)), 0
    for k in np.argsort(d, kind="stable"):
        while ptr < len(order) and tp[order[ptr]] <= d[k]:
            i = order[ptr]
            ptr += 1
            m = pool["sum"] / pool["n"] if pool["n"] else 0.0
            dev = (e[i] - m) ** 2
            q = hist[min(int(QUANT * len(hist)), len(hist) - 1)] if len(hist) >= 2 else dev
            c = min(dev, q)
            t = tick[i]
            s2[t] = c if n[t] == 0 else (1 - a) * s2[t] + a * c
            n[t] += 1
            bisect.insort(hist, dev)
            pool["n"] += 1
            pool["sum"] += e[i]
            pool["sq"] += c
        if pool["n"] < MIN_SES * len(names):
            continue
        o, sb = owner[tick[k]], pool["sq"] / pool["n"]
        if np.isfinite(s2[o]):
            out[k] = np.exp(np.clip(0.5 * (s2[o] - sb) * n[o] / (n[o] + K_SHRINK), -CAP, CAP))
    return out


def lam2c(df: pd.DataFrame) -> np.ndarray:
    return df["lf"].to_numpy(float) + np.log(_mult(df, True))


def lam2s(df: pd.DataFrame) -> np.ndarray:
    return df["lf"].to_numpy(float) + np.log(_mult(df, False))
