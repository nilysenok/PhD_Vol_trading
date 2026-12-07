"""Формула HAR-J `K14.L6250.J5-6-8-10-12.W62.U125` (RAZVEDKA_HARJ.md, раздел 1): 9 регрессоров в шкале формы λ = 0,625, МНК по бумаге с константой, фильтр двух границ, обратное преобразование.

RV^λ_(t+h) = a + b_d·RV_t^λ + b_w·RV5_t^λ + b_m·RV22_t^λ + g_0·J_t^λ + Σ g_k·J_(t−k)^λ, k = 5, 6, 8, 10, 12.
Фильтр: ŷ не конечен, ŷ < min цели обучения (своей бумаги и якоря) или ŷ > 1,25·max → среднее цели. F = clip(z, 0)^(1/λ), пол 1e-10. Поправки смещения нет.
Поля `Spec`, помеченные «мутант», нужны только тестам подложенных ошибок; в боевом `SPEC` они на значениях базовой версии.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class Inadmissible(Exception):
    """Бумага на якоре: меньше порога пар или вырожденная матрица — оценки нет."""


@dataclass(frozen=True)
class Spec:
    lam: float = 0.625
    lagi: tuple = (5, 6, 8, 10, 12)
    k_up: float = 1.25
    n_min: int = 250
    window_months: int = 62
    eps: float = 1e-10
    feat_shift: int = 0  # мутант: признаки берутся на feat_shift строк вперёд (заглядывание)
    train_end_lag: int = 2  # обучение якоря Y: дата ≤ 31.12.(Y − train_end_lag); мутант: 1
    filter_scope: str = "own"  # границы фильтра по цели обучения своей бумаги; мутант "all" — всех бумаг
    early_tp_inside: bool = False  # мутант: у раннего якоря цель обучающей пары может лежать внутри своего квартала

    @property
    def win_rows(self) -> int:
        return max(22, max(self.lagi) + 1)  # строки окна, задетые дефектным днём


SPEC = Spec()


def power(a, lam: float) -> np.ndarray:
    return np.asarray(a, dtype=float) ** lam


def rv_pos(p: pd.DataFrame) -> pd.Series:
    """RV с подстановкой последнего положительного значения бумаги (rv ≤ 0 в регрессорах)."""
    return p["rv"].where(~(p["rv"] <= 0)).groupby(p["ticker"], sort=False).ffill()


def regressors(p: pd.DataFrame, spec: Spec = SPEC) -> tuple:
    """(X в шкале формы, ok): столбцы RV_t, RV5_t, RV22_t, J_t, J_(t−k) для k из `spec.lagi`; ok — все девять конечны (окна полные)."""
    g = p.groupby("ticker", sort=False)
    s = rv_pos(p)
    gs = s.groupby(p["ticker"], sort=False)
    cols = [s, gs.transform(lambda x: x.rolling(5).mean()), gs.transform(lambda x: x.rolling(22).mean()), p["jump"]]
    cols += [g["jump"].shift(k) for k in spec.lagi]
    raw = pd.concat(cols, axis=1)
    if spec.feat_shift:
        raw = raw.groupby(p["ticker"], sort=False).shift(-spec.feat_shift)
    raw = raw.to_numpy(dtype=float)
    ok = np.isfinite(raw).all(axis=1)
    return power(np.clip(np.nan_to_num(raw), 0.0, None), spec.lam), ok


def target_z(y, spec: Spec = SPEC) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return power(np.clip(np.where(np.isfinite(y), y, 1.0), 0.0, None), spec.lam)


def to_f(z, spec: Spec = SPEC) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return np.clip(np.power(np.clip(z, 0.0, None), 1.0 / spec.lam), spec.eps, None)


def ols(Z: np.ndarray, y: np.ndarray) -> tuple:
    b, _, rank, _ = np.linalg.lstsq(Z, y, rcond=None)
    return b, int(rank)


def filt(z, lo: float, hi: float, mean: float, k_up: float) -> tuple:
    """(z после фильтра, признак замены, замена сверху): не конечный, ниже lo или строго выше k_up·hi → mean."""
    z = np.asarray(z, dtype=float)
    with np.errstate(invalid="ignore"):
        bad = ~np.isfinite(z) | (z < lo) | (z > k_up * hi)
        up = np.isfinite(z) & (z > k_up * hi)
    return np.where(bad, mean, z), bad, up


def fit_predict(X, yt, own, te, spec: Spec = SPEC, pool=None) -> dict:
    """Оценка по строкам `own` (обучение одной бумаги и якоря), прогноз для строк `te`. `pool` — только мутант: строки для границ фильтра."""
    if len(own) < spec.n_min:
        raise Inadmissible(f"пар {len(own)} < {spec.n_min}")
    Z = np.column_stack([X[own], np.ones(len(own))])
    b, rank = ols(Z, yt[own])
    if rank < Z.shape[1]:
        raise Inadmissible(f"ранг {rank} < {Z.shape[1]}")
    with np.errstate(all="ignore"):
        zraw = np.column_stack([X[te], np.ones(len(te))]) @ b
    ref = yt[own] if pool is None else yt[pool]
    z, repl, up = filt(zraw, float(ref.min()), float(ref.max()), float(ref.mean()), spec.k_up)
    f = to_f(z, spec)
    undo = repl & np.isfinite(zraw) & (zraw > 0)  # «без замен»: ŷ^(1/λ) там, где ŷ > 0
    f_nof = np.where(undo, to_f(np.where(undo, zraw, 0.0), spec), f)
    contrib = X[te][:, :9] * b[:9]
    parts = {"v_den": contrib[:, 0], "v_nedelya": contrib[:, 1], "v_mesyac": contrib[:, 2], "v_skachok": contrib[:, 3:].sum(axis=1), "v_const": np.full(len(te), b[9])}
    return {"f": f, "f_nof": f_nof, "z": z, "zraw": zraw, "repl": repl, "up": up, "coef": b, **parts}
