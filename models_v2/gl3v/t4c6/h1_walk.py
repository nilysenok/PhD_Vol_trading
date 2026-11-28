"""Р5-C6H1: помесячная поправка ступеней N1, G2 и контролей (карточка C6_CARD_h1.md разд. 3, 5); без регистрации и счёта (83).

Форма: h = γ₀ + γ₁·x̃, x̃ = clip((x − μ)/s, −4, 4), μ и s (ddof = 1) — по обучению (строки пула с конечным x);
γ — QLIKE + λγ₁², λ = 1e-3 (`c1_fit.fit_point`); затем оператор S: ln A = clip(h) − ln mean_T e^h (`c1_fit.apply_s`).
ln F = ln F⁰ + ln A. Строка с нефинитным x или пул < 252 закрытых сессий (с конечным x) — база. «Закрыто + 1» запрещено (пул — `wf.walk`: t⁺ в прошлых месяцах).
Показатель `mean_a` — среднее множителя на обучении, измеренное на применённом множителе (класс № 205).
Контроли: сдвиг на 252 сессии бумаги без переноса (N1p, G2p); к2 — блоки по 22 сессии внутри бумаги, seed 1…19 (без `np.roll`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_fit as F, c1_stage as ST
from models_v2.gl3v.t4c5.h1_core import perm_blocks

SHIFT, BLOCK = 252, 22
# имя -> (столбец признака, контроль)
SPEC = {"N1": ("q", None), "N1p": ("q", "shift"), "N1k": ("q", "perm"),
        "G2": ("xG", None), "G2p": ("xG", "shift"), "G2k": ("xG", "perm")}


def shifted(feat: pd.DataFrame, col: str, k: int = SHIFT) -> pd.Series:
    """Сдвиг по сессиям бумаги вперёд на k, первые k — NaN (без переноса)."""
    return feat.groupby("ticker", sort=False)[col].shift(k)


def permuted(feat: pd.DataFrame, col: str, seed: int) -> pd.Series:
    """Блоки по 22 сессии бумаги переставлены случайно (seed на бумагу), значения те же."""
    out = pd.Series(np.nan, index=feat.index)
    for i, (_, g) in enumerate(feat.groupby("ticker", sort=False)):
        out.loc[g.index] = perm_blocks(g[col].reset_index(drop=True), seed * 1000 + i).to_numpy()
    return out


def x_of(name: str, fr: pd.DataFrame, feat: pd.DataFrame, seed: int | None = None) -> np.ndarray:
    """Признак по строкам кадра `fr` (ключ — ticker, date); `feat` — склад по сессиям, отсортированный по (ticker, date)."""
    col, ctl = SPEC[name]
    s = feat[col]
    if ctl == "shift":
        s = shifted(feat, col)
    elif ctl == "perm":
        if seed is None:
            raise ValueError("к2 требует seed 1…19")
        s = permuted(feat, col, seed)
    ser = pd.Series(s.to_numpy(float), index=pd.MultiIndex.from_arrays([feat["ticker"], feat["date"]]))
    idx = pd.MultiIndex.from_arrays([fr["ticker"], fr["date"]])
    return ser.reindex(idx).to_numpy(float)


def corr_walk(fr: pd.DataFrame, steps: list, x: np.ndarray, lf0: np.ndarray, lam: float = F.LAM) -> tuple:
    """-> (ln F, журнал месяцев). lf0 — ln F⁰ слота (для N1 — B0, для G2 — выход N1)."""
    y = fr["y"].to_numpy(float)
    good = np.isfinite(x) & np.isfinite(lf0) & (y > 0)

    def fn(tr, te):
        okt = tr[good[tr]]
        if ST.nses(fr, okt) < ST.MIN_CORR:
            return lf0[te], {"mean_a": 1.0, "on": False}
        mu, sd = F.std_fit(x[okt][:, None])
        Zt = F.std_apply(x[okt][:, None], mu, sd)
        Xt = np.c_[np.ones(len(okt)), Zt]
        g = F.fit_point(Xt, y[okt] / np.exp(lf0[okt]), lam)
        hT = Xt @ g
        ln_t, _ = F.apply_s(hT, hT)
        rte = te[good[te]]
        Zr = F.std_apply(x[rte][:, None], mu, sd)
        ln_r, _ = F.apply_s(hT, np.c_[np.ones(len(rte)), Zr] @ g)
        out = lf0[te].copy()
        out[np.isin(te, rte)] += ln_r
        return out, {"mean_a": float(np.mean(np.exp(ln_t))), "on": True, "g0": float(g[0]), "g1": float(g[1])}
    return ST.walk(fr, steps, fn)


def run_step(name: str, fr: pd.DataFrame, feat: pd.DataFrame, lf0: np.ndarray, steps: list | None = None,
             seed: int | None = None) -> tuple:
    if name not in SPEC:
        raise KeyError(f"неизвестная ступень {name!r}: {sorted(SPEC)}")
    steps = ST.steps_of(fr) if steps is None else steps
    return corr_walk(fr, steps, x_of(name, fr, feat, seed), lf0)


def ztilde(fr: pd.DataFrame, steps: list, x: np.ndarray) -> np.ndarray:
    """x̃ по строкам тестового месяца с μ, s по пулу месяца (для Р-Г2); NaN — пула нет или x нефинитен."""
    y = fr["y"].to_numpy(float)
    good = np.isfinite(x) & (y > 0)
    out = np.full(len(fr), np.nan)
    for st in steps:
        okt = st.train[good[st.train]]
        if ST.nses(fr, okt) < ST.MIN_CORR:
            continue
        mu, sd = F.std_fit(x[okt][:, None])
        rte = st.test[good[st.test]]
        out[rte] = F.std_apply(x[rte][:, None], mu, sd)[:, 0]
    return out
