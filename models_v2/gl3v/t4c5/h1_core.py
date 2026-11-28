"""Р5-C5H1: ядро ступеней M1 (панельная неожиданность), карточка C5_CARD_h1.md разд. 3 S2, C5_CARD_h5.md S2; GATES_H1.md.

Кадр — `date, ticker, tp, y, lf` (lf = ln F базы B0, y — цель шкалы О, tp = t⁺ > date).
ẽ_{i,d} = ln y − lf строки бумаги, у которой t⁺ = d: пара закрыта в d. Все оценки на дате d — только пары t⁺ ≤ d;
γ ∈ [0, 1] помесячно по парам пула t⁺ ≤ конца предыдущего месяца (минимум QLIKE, выпуклая задача, бисекция); < MIN_SESS закрытых сессий пула → γ = 0.
Расширяющееся среднее z̄ — по датам строго до d. Нет `np.roll`: сдвиг — `Series.shift` (без переноса). Без регистрации и счёта (83).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_SESS, MIN_TICK, SHIFT, BLOCK, GAMMA_MAX = 126, 12, 252, 22, 1.0
COLS = ("date", "ticker", "tp", "y", "lf")


def check_frame(fr: pd.DataFrame) -> None:
    miss = [c for c in COLS if c not in fr.columns]
    if miss:
        raise ValueError(f"кадр без столбцов {miss}")
    if not (fr["tp"] > fr["date"]).all():
        raise ValueError("tp ≤ date: «закрыто + 1» и нулевой горизонт запрещены")


def errors(fr: pd.DataFrame) -> pd.DataFrame:
    """Широкая таблица ẽ: строки — дата t⁺ (дата закрытия пары), столбцы — бумаги; повтор (t⁺, бумага) — ValueError."""
    check_frame(fr)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.log(fr["y"].to_numpy(float)) - fr["lf"].to_numpy(float)
    e = np.where(np.isfinite(e), e, np.nan)
    return fr.assign(e=e).pivot(index="tp", columns="ticker", values="e")


def z_series(E: pd.DataFrame, min_n: int = MIN_TICK) -> pd.Series:
    """z_d — среднее ẽ по бумагам, если их ≥ min_n, иначе NaN (строка — база)."""
    n = E.notna().sum(axis=1)
    return E.mean(axis=1).where(n >= min_n)


def expanding_prior(s):
    """Расширяющееся среднее по датам строго до текущей (NaN пропускаются)."""
    return s.expanding().mean().shift(1)


def window_mean(s, w: int):
    """Среднее по w последним датам ≤ d; все w нужны."""
    return s.rolling(w, min_periods=w).mean()


def shift_series(s, k: int):
    """Сдвиг на k позиций календаря вперёд без переноса: первые k — NaN."""
    return s.shift(k)


def perm_blocks(s: pd.Series, seed: int, block: int = BLOCK) -> pd.Series:
    """Контроль к2: полные блоки по `block` дат переставлены случайно, неполный хвост остаётся; значения те же, привязка ко времени разрушена."""
    v, nb = s.to_numpy(float).copy(), len(s) // block
    order = np.random.default_rng(seed).permutation(nb)
    head = v[: nb * block].reshape(nb, block)[order].reshape(-1)
    v[: nb * block] = head
    return pd.Series(v, index=s.index)


def x_common(E: pd.DataFrame, w: int = 1, min_n: int = MIN_TICK, shift: int = 0, seed: int | None = None) -> pd.Series:
    """x_d = z − z̄ (w = 1) или z⁵ − z̄⁵ (w = 5); shift — M1p/M1wp; seed — перестановка z блоками (к2)."""
    z = z_series(E, min_n)
    if seed is not None:
        z = perm_blocks(z, seed)
    if w > 1:
        z = window_mean(z, w)
    x = z - expanding_prior(z)
    return shift_series(x, shift) if shift else x


def x_own(E: pd.DataFrame, w: int = 1) -> pd.DataFrame:
    """M1o/M1wo: то же по своей бумаге (ẽ_i вместо z)."""
    z = window_mean(E, w) if w > 1 else E
    return z - expanding_prior(z)


def lookup_common(fr: pd.DataFrame, x: pd.Series) -> np.ndarray:
    return x.reindex(fr["date"]).to_numpy(float)


def lookup_own(fr: pd.DataFrame, xw: pd.DataFrame) -> np.ndarray:
    ri, ci = xw.index.get_indexer(fr["date"]), xw.columns.get_indexer(fr["ticker"])
    ok = (ri >= 0) & (ci >= 0)
    arr = xw.to_numpy(float)
    return np.where(ok, arr[np.where(ok, ri, 0), np.where(ok, ci, 0)], np.nan)


def fit_gamma(y: np.ndarray, lf: np.ndarray, x: np.ndarray) -> float:
    """argmin_{γ∈[0,1]} Σ QLIKE(y, exp(lf + γx)); QLIKE = r·e^{−γx} − ln r + γx − 1, r = y/F; производная монотонна → бисекция."""
    if len(y) == 0:
        return 0.0
    r = y / np.exp(lf)

    def dq(g: float) -> float:
        return float(np.sum(x * (1.0 - r * np.exp(-g * x))))

    if dq(0.0) >= 0.0:
        return 0.0
    if dq(GAMMA_MAX) <= 0.0:
        return GAMMA_MAX
    lo, hi = 0.0, GAMMA_MAX
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if dq(mid) < 0.0 else (lo, mid)
    return 0.5 * (lo + hi)


def pool_mask(tp: np.ndarray, start: np.datetime64) -> np.ndarray:
    """Пул месяца: пары с t⁺ ≤ конца предыдущего месяца (t⁺ < начала месяца)."""
    return tp < start


def walk_gamma(fr: pd.DataFrame, x: np.ndarray, min_sess: int = MIN_SESS) -> tuple:
    """ln F = lf + γ_m·x по месяцам; строки с нефинитным x — база; возврат (ln F, {месяц: γ})."""
    check_frame(fr)
    lf, y = fr["lf"].to_numpy(float), fr["y"].to_numpy(float)
    tp = fr["tp"].to_numpy("datetime64[ns]")
    ok = np.isfinite(x) & np.isfinite(lf) & (y > 0)
    mi = (fr["date"].dt.year * 12 + fr["date"].dt.month - 1).to_numpy()
    out, gam = lf.copy(), {}
    for m in np.unique(mi):
        start = np.datetime64(f"{m // 12:04d}-{m % 12 + 1:02d}-01")
        pool = pool_mask(tp, start) & ok
        g = 0.0 if len(np.unique(tp[pool])) < min_sess else fit_gamma(y[pool], lf[pool], x[pool])
        gam[f"{m // 12:04d}-{m % 12 + 1:02d}"] = g
        rows = (mi == m) & ok
        out[rows] = lf[rows] + g * x[rows]
    return out, gam
