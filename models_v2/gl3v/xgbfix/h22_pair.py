"""Лист H22, П9 и П10 (дополнение 04.12 (круг 2), записано после счёта, на вердикт по правилам не влияет): бутстрап пары «L6 против исходной» на общих строках.

Панель пары `Lp` (date, ticker, rv, year, a, b): a — потеря L6, b — потеря исходной спецификации. Поток выборок — тот же, что у П4 (`h22_boot.draws`: `boot.stationary_indices`,
seed 2811, блок 44, пачки по 500): М17* ряда a совпадает с `h22_boot.dates` побитно. На каждой выборке считаются М17* и D1* обоих рядов; по ним — доля выборок, где a не лучше b, и
точка, при которой доля выборок ≥ цели не превышает порога П4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..stat import boot
from . import h22_boot as B
from . import h22_core as C
from . import h22_d1 as D1


def draws(Lp: pd.DataFrame, block: int, n: int = B.B_MAIN, seed: int = B.SEED):
    """Пачки выборок по датам (как `h22_boot.draws`): (W, A, Bm, P, dates); A, Bm — потери рядов a и b, P — маска наличия."""
    A, Bm, P, _ = boot.wide(Lp)
    T, rng = len(A), np.random.default_rng(seed)
    dts = np.sort(Lp["date"].unique())
    for s in range(0, n, B.CHUNK):
        idx = boot.stationary_indices(T, block, min(B.CHUNK, n - s), rng)
        yield np.stack([np.bincount(r, minlength=T) for r in idx]).astype(float), A, Bm, P, dts


def stars(Lp: pd.DataFrame, block: int = B.BLOCK_MAIN, n: int = B.B_MAIN, seed: int = B.SEED, years=C.YEARS) -> dict:
    """М17* и D1* рядов a и b по n выборкам: ключи m17_a, m17_b, d1_a, d1_b (массивы длины n)."""
    out = {k: [] for k in ("m17_a", "m17_b", "d1_a", "d1_b")}
    for W, A, Bm, P, dts in draws(Lp, block, n, seed):
        M = D1.year_masks(dts, years)
        out["m17_a"].append(B.m17_star(W, A, P))
        out["m17_b"].append(B.m17_star(W, Bm, P))
        out["d1_a"].append(D1.d1_star(W, A, P, M))
        out["d1_b"].append(D1.d1_star(W, Bm, P, M))
    return {k: np.concatenate(v) for k, v in out.items()}


def not_better(a: np.ndarray, b: np.ndarray) -> float:
    """Доля выборок, где ряд a не лучше ряда b (потеря a ≥ потери b; ничья — «не лучше»); нечисловые выборки в числитель не входят, знаменатель — все выборки."""
    with np.errstate(invalid="ignore"):
        return float(np.count_nonzero(a >= b)) / len(a)


def delta_pct(a, b):
    """Разность, % = 100·(a / b − 1); отрицательная — потеря a ниже потери b."""
    return 100.0 * (np.asarray(a, float) / np.asarray(b, float) - 1.0)


def delta_summary(a: np.ndarray, b: np.ndarray) -> dict:
    """Δ*, % по выборкам: доля «a не лучше b», число нечисловых и процентили 5 / 50 / 95 по числовым."""
    d = delta_pct(a, b)
    ok = d[np.isfinite(d)]
    return {"B": len(a), "share_not_better": not_better(a, b), "n_invalid": int(len(d) - len(ok)), "p05": float(np.percentile(ok, 5)),
            "p50": float(np.percentile(ok, 50)), "p95": float(np.percentile(ok, 95))}


def needed_point(x: np.ndarray, point: float, goal: float = C.GOAL, max_share: float = B.MAX_SHARE) -> float:
    """Точка, ниже которой доля выборок с величиной ≥ цели не превышает `max_share` при сдвиге всех потерь пропорционально (М17* → s·М17*, s = точка / `point`).

    Разрешено k = ⌊max_share·B⌋ выборок ≥ цели; значит цель / s должна быть строго выше (k + 1)-го наибольшего значения: s < цель / x_(k+1), точка < point·цель / x_(k+1)
    (граница открыта: при равенстве выборок ≥ цели уже k + 1). Нечисловых выборок в числителе нет, знаменатель — все выборки; если конечных значений не больше k — любая точка (inf).
    """
    k = int(np.floor(max_share * len(x) + 1e-9))
    xs = np.sort(x[np.isfinite(x)])[::-1]
    return float("inf") if len(xs) <= k else float(point * goal / xs[k])
