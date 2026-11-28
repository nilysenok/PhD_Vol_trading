"""Р5-C6H5: ступень AG — итерированный путь h1 (HAR S1 + импульс D1 на шаге 1), уровень от прямой модели, карточка C6_CARD_h5.md разд. 3 S2.

Цель шкалы О для h = 5 — RV ОДНОГО дня t + 5 (`common/data.py`: y5 = rv.shift(−5)), поэтому R̂_{d+5} прямо сопоставим с целью (см. G_h5.md).
Шаг 1: ln R̂_{d+1} = X1·β_Y + α_Y + ln A^{D1}_d (X1 — окна d/w/m по наблюдённой RV, коэффициенты — шаг года Y даты d).
Шаги k = 2…5: те же коэффициенты; окна кончаются днём d + k − 1, будущие дни d + 1…d + k − 1 — exp(ln R̂), прошлые — наблюдённая RV (никогда RV дней > d).
Комбинация: ln F = ln F⁰ + β·x, x = (ln F_it − m_it) − (ln F⁰ − m₀); m — расширяющиеся PIT-средние бумаги по датам ≤ d (≥ MIN_M значений), β ∈ [0, 1] помесячно (`h1_core.walk_gamma`).
Без регистрации и счёта (83).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c5 import h1_core as C

STEPS, MIN_M, EPS = 5, 250, 1e-10
DEV_END = pd.Timestamp("2021-12-31")


def windows(rv: np.ndarray, tick: np.ndarray, w: int = 22) -> np.ndarray:
    """(n, w): для строки i — RV последних w строк своей бумаги, оканчивающихся на i (NaN, пока истории < w). Строки упорядочены по дате внутри бумаги."""
    W = np.full((len(rv), w), np.nan)
    for t in pd.unique(tick):
        ix = np.flatnonzero(tick == t)
        v = np.concatenate([np.full(w - 1, np.nan), rv[ix]])
        W[ix] = np.lib.stride_tricks.sliding_window_view(v, w)
    return W


def _ln(x: np.ndarray) -> np.ndarray:
    return np.log(np.clip(x, EPS, None))  # NaN остаётся NaN (в отличие от `feat.lg`)


def ag_path(X1: np.ndarray, W: np.ndarray, years: np.ndarray, models: dict, imp: np.ndarray, steps: int = STEPS, full: bool = False):
    """ln R̂_{d+steps} (full=True — список ln R̂_{d+1…d+steps}). X1 — регрессоры шага 1 (NaN — строка не определена), W — окна RV (n, 22), years — год даты d,
    models — {год: (coef, intercept)} S1, imp — ln A^{D1}_d (NaN → строка не определена). Все шаги одной арифметикой `X @ coef + intercept` на строках года d."""
    n = len(X1)

    def apply(X):
        out = np.full(n, np.nan)
        for y, (coef, ic) in models.items():
            r = years == y
            out[r] = X[r] @ coef + ic
        return out

    cur = apply(X1) + imp
    path, Wc = [cur], W.copy()
    for _ in range(2, steps + 1):
        Wc = np.concatenate([Wc[:, 1:], np.exp(cur)[:, None]], axis=1)
        cur = apply(_ln(np.column_stack([Wc[:, -1], Wc[:, -5:].mean(axis=1), Wc.mean(axis=1)])))
        path.append(cur)
    return path if full else cur


def centered_diff(fr: pd.DataFrame, ln_it: np.ndarray, min_m: int = MIN_M) -> np.ndarray:
    """x = (ln F_it − m_it) − (ln F⁰ − m₀); m — расширяющееся среднее по строкам бумаги с датой ≤ d, где оба ряда конечны; < min_m значений → NaN (строка = база).
    Строки `fr` упорядочены по дате внутри бумаги."""
    lf = fr["lf"].to_numpy(float)
    both = np.isfinite(ln_it) & np.isfinite(lf)
    tick = fr["ticker"].to_numpy()
    a = pd.Series(np.where(both, ln_it, np.nan), index=fr.index)
    b = pd.Series(np.where(both, lf, np.nan), index=fr.index)
    ma = a.groupby(tick, sort=False).transform(lambda s: s.expanding(min_periods=min_m).mean()).to_numpy()
    mb = b.groupby(tick, sort=False).transform(lambda s: s.expanding(min_periods=min_m).mean()).to_numpy()
    return np.where(both, (ln_it - ma) - (lf - mb), np.nan)


def walk_ag(fr: pd.DataFrame, ln_it: np.ndarray, min_m: int = MIN_M, min_sess: int = C.MIN_SESS) -> tuple:
    """ln F = ln F⁰ + β_m·x помесячно по закрытым парам пула (β ∈ [0, 1], QLIKE); возврат (ln F, {месяц: β})."""
    return C.walk_gamma(fr, centered_diff(fr, ln_it, min_m), min_sess)


def load_impulse(path, dev_end: pd.Timestamp = DEV_END) -> pd.Series:
    """ln A^{D1}_d = ln f_F − ln f_L по ряду гибрида h1 (`T4C4K.full_h1`), индекс (date, ticker). Только пары h1 с t⁺ ≤ dev_end; позже — не читается дальше фильтра."""
    d = pd.read_parquet(path, columns=["date", "ticker", "tp", "f_F", "f_L"])
    d = d[d["tp"] <= dev_end]
    s = np.log(d["f_F"].to_numpy(float)) - np.log(d["f_L"].to_numpy(float))
    return pd.Series(s, index=pd.MultiIndex.from_arrays([d["date"], d["ticker"]], names=["date", "ticker"]))
