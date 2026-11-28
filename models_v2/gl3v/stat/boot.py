"""Совместный стационарный блочный бутстрап по датам (Ж-314, (45)) и не меньшая эффективность ((42), `ni_upper`).

Единица повторной выборки — дата окна целиком: все бумаги даты входят вместе, межбумажная зависимость сохраняется.
Политис–Романо: длина блока геометрическая со средним max(22, 2h), циркулярно. p — центрированное среднее D_t, одностороннее «новая лучше».
Интервал разности М17: в каждой выборке средняя потеря бумаги по выбранным датам, затем среднее по 17 (как `common.m17`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import m17
from . import core

SEED = 2811  # объявлен до счёта (STAT_CARD, §3)
B_MAIN = 9999
B_NI = 2000
LOSS_MAX_PCT, UPPER_MAX_PCT = 0.5, 1.0  # (42а), (42б)


def mean_block(h: int) -> int:
    """Средняя длина блока (45): max(22, 2h) сессий."""
    return max(22, 2 * h)


def stationary_indices(T: int, block: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """B×T индексов стационарного бутстрапа (циркулярно): новый блок с вероятностью 1/block, старт блока — равномерный."""
    pos = np.arange(T)
    new = rng.random((B, T)) < 1.0 / block
    new[:, 0] = True
    start = rng.integers(0, T, size=(B, T))
    last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    return ((np.take_along_axis(start, last, axis=1) + (pos - last)) % T).astype(np.int32)


def wide(L: pd.DataFrame) -> tuple:
    """Матрицы дата × бумага: потери a, потери b (0 там, где строки нет), маска наличия и вектор D_t по тем же датам."""
    dates = np.sort(L["date"].unique())
    ti = pd.Index(np.sort(L["ticker"].unique()))
    r = np.searchsorted(dates, L["date"].to_numpy())
    c = ti.get_indexer(L["ticker"])
    shape = (len(dates), len(ti))
    A, Bm, P = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    A[r, c], Bm[r, c], P[r, c] = L["a"].to_numpy(float), L["b"].to_numpy(float), 1.0
    return A, Bm, P, core.d_series(L).to_numpy()


def resample(L: pd.DataFrame, h: int, B: int, seed: int = SEED, chunk: int = 500):
    """Генератор по пачкам: (D̄* по выборкам, Λ* = 100·(М17_a*/М17_b* − 1) по выборкам); у выборки без строки бумаги Λ* = NaN."""
    A, Bm, P, D = wide(L)
    T, rng, blk = len(D), np.random.default_rng(seed), mean_block(h)
    for s in range(0, B, chunk):
        c = min(chunk, B - s)
        idx = stationary_indices(T, blk, c, rng)
        W = np.stack([np.bincount(row, minlength=T) for row in idx]).astype(float)
        cnt = W @ P
        with np.errstate(invalid="ignore", divide="ignore"):
            qa, qb = (W @ A) / cnt, (W @ Bm) / cnt
            lam = 100.0 * (qa.mean(axis=1) / qb.mean(axis=1) - 1.0)
        yield (W @ D) / T, lam


def boot_m17(L: pd.DataFrame, h: int, B: int = B_MAIN, seed: int = SEED) -> dict:
    """p бутстрапа для D̄ (центрированное, одностороннее «a лучше b») и процентили Λ (a против b), %: p10, p90, число невалидных выборок."""
    D = core.d_series(L).to_numpy()
    obs = float(D.mean())
    dstar, lam = [], []
    for ds, la in resample(L, h, B, seed):
        dstar.append(ds)
        lam.append(la)
    dstar, lam = np.concatenate(dstar), np.concatenate(lam)
    ok = np.isfinite(lam)
    p = (1.0 + float(np.sum(dstar - obs >= obs))) / (len(dstar) + 1.0)
    return {"p_boot": p, "B": B, "block": mean_block(h), "seed": seed, "lam_p10": float(np.percentile(lam[ok], 10)),
            "lam_p90": float(np.percentile(lam[ok], 90)), "n_invalid": int((~ok).sum())}


def ni_upper(series_simple: list, series_exact: list, h: int, window: str = "dev", B: int = B_NI, L: pd.DataFrame | None = None) -> dict:
    """Не меньшая эффективность (42): простая (a) против точной (b). Λ — потеря М17 в %, верхняя граница — 90-й процентиль Λ*; принята при (а) и (б)."""
    L = core.pair_losses(series_simple, series_exact, h, window) if L is None else L
    q = m17.m17(m17.per_ticker(L, ["a", "b"], sorted(L["year"].unique())))
    lam = 100.0 * (float(q["a"]) / float(q["b"]) - 1.0)
    bt = boot_m17(L, h, B)
    return {"m17_simple": float(q["a"]), "m17_exact": float(q["b"]), "loss_pct": lam, "upper90_pct": bt["lam_p90"], "B": B,
            "cond_a": bool(lam <= LOSS_MAX_PCT), "cond_b": bool(bt["lam_p90"] <= UPPER_MAX_PCT),
            "accepted": bool(lam <= LOSS_MAX_PCT and bt["lam_p90"] <= UPPER_MAX_PCT), "n_invalid": bt["n_invalid"]}
