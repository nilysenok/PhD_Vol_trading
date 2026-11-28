"""Р4-T4C4: ступени E3–E6 цикла 4 как месячные прогоны (`c1_stage.walk`: обучение — пары с t⁺ ≤ конца предыдущего месяца, «закрыто + 1» запрещено).

- `level_walk` — E3: ln F = ln F⁰ + c, c = ln mean(y/F⁰) по закрытым парам пула (L1, оптимум QLIKE для множителя; не медиана — медиана смещена по Йенсену, C3 A4); E3s — плацебо: c по одному блоку из 22 закрытых сессий;
- `mix_walk` — E4 (z = `lr`, долгосрочный якорь) и E5 (z = `ls`, прогноз H другого горизонта): ln F = (1 − w)·ln F⁰ + w·z, w ∈ [0, 1] — QLIKE по закрытым парам пула, где z определён; без z строка — база;
- `ticker_walk` — E6: ln F = ln F⁰ + (c_t − c₀), c_t = L1 по закрытым парам бумаги, сжатие к пулу c₀ с весом `K_TICK` пар; E6p — смещения приписаны соседней бумаге (по списку).
До MIN_POOL (126) закрытых сессий w = 0 (база); поправки уровня — до MIN_CORR (252) закрытых сессий нет.
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4 import c1_fit as F, c1_stage as S

MIN_POOL, MIN_CORR, BLOCK, K_TICK = S.MIN_POOL, S.MIN_CORR, 22, 250


def block_rows(fr, tr: np.ndarray) -> np.ndarray:
    """Строки `tr` одного случайного блока из BLOCK закрытых сессий (seed = число строк обучения)."""
    d = fr["date"].to_numpy()[tr]
    u = np.unique(d)
    k = int(np.random.default_rng(len(tr)).integers(max(len(u) // BLOCK, 1)))
    lo, hi = u[k * BLOCK], u[min((k + 1) * BLOCK, len(u)) - 1]
    return tr[(d >= lo) & (d <= hi)]


def level_walk(fr, steps, lf: np.ndarray, placebo: bool = False):
    y = fr["y"].to_numpy(float)

    def fn(tr, te):
        if S.nses(fr, tr) < MIN_CORR:
            return lf[te], {"c": 0.0}
        rows = block_rows(fr, tr) if placebo else tr
        c = F.level_l1(y[rows], lf[rows])
        return lf[te] + c, {"c": c}
    return S.walk(fr, steps, fn)


def mix_walk(fr, steps, lf: np.ndarray, z: np.ndarray):
    """ln F = (1 − w)·lf + w·z там, где z определён; w — по закрытым парам с определённым z (минимум 126 закрытых сессий)."""
    y, ok = fr["y"].to_numpy(float), np.isfinite(z)

    def fn(tr, te):
        trm = tr[ok[tr]]
        if S.nses(fr, trm) < MIN_POOL:
            return lf[te], {"w": 0.0}
        w = F.fit_pi(y[trm], lf[trm], z[trm])
        return np.where(ok[te], (1.0 - w) * lf[te] + w * np.where(ok[te], z[te], 0.0), lf[te]), {"w": w}
    return S.walk(fr, steps, fn)


def ticker_walk(fr, steps, lf: np.ndarray, shifted: bool = False):
    y, tick = fr["y"].to_numpy(float), fr["ticker"].to_numpy()
    names = sorted(set(tick))
    owner = {t: names[(i + 1) % len(names)] if shifted else t for i, t in enumerate(names)}

    def fn(tr, te):
        if S.nses(fr, tr) < MIN_CORR:
            return lf[te], {"n_t": 0}
        c0, dev = F.level_l1(y[tr], lf[tr]), {}
        for t in names:
            r = tr[tick[tr] == t]
            dev[t] = (len(r) * F.level_l1(y[r], lf[r]) + K_TICK * c0) / (len(r) + K_TICK) - c0 if len(r) else 0.0
        return lf[te] + np.array([dev[owner[t]] for t in tick[te]]), {"n_t": len(names)}
    return S.walk(fr, steps, fn)
