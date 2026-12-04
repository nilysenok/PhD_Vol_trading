"""H22B: детекторы утечек и тождеств. Каждый принимает «сборщик» (боевой или мутант) и возвращает True, если нарушения нет.

Боевые сборщики — `rel.train_target`, `train.split_fit`, `rel.rel_features`, `rel.combine`, `rel.perm_in_blocks`; в тестах им подкладываются мутанты.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def target_pit(builder, pr: pd.DataFrame, edge: pd.Timestamp) -> bool:
    """Цель обучения строится только по парам t⁺ ≤ edge: индекс не выходит за границу и значения не зависят от y пар позже."""
    a = builder(pr, edge)
    if not len(a) or pr.loc[a.index, "tp"].max() > edge:
        return False
    bad = pr.copy()
    bad.loc[bad["tp"] > edge, "y"] *= 7.0
    b = builder(bad, edge)
    ix = a.index.intersection(b.index)
    return bool(np.allclose(a.loc[ix].to_numpy(), b.loc[ix].to_numpy(), equal_nan=True, rtol=0, atol=0))


def split_ok(split_fn, pr: pd.DataFrame, Y: int) -> dict:
    """Обучающие строки шага Y: t⁺ ≤ 31.12.(Y−2) (эмбарго по t⁺ и h = 22), блок Y−1 не в обучении, строки года Y−2 есть."""
    fit = np.asarray(split_fn(pr, Y))
    edge = pd.Timestamp(Y - 2, 12, 31)
    f = pr.loc[fit]
    return {"tp_edge": bool(f["tp"].max() <= edge), "no_block_prev": bool(f["date"].max() < pd.Timestamp(Y - 1, 1, 1)),
            "nonempty": bool((f["date"].dt.year == Y - 2).any())}


def feat_pit(builder, df: pd.DataFrame, d0: pd.Timestamp) -> bool:
    """Относительные признаки даты ≤ d0 не меняются от порчи панели позже d0."""
    a = builder(df)[0]
    bad = df.copy()
    late = bad["date"] > d0
    for c in bad.columns.difference(["date", "ticker"]):
        bad.loc[late, c] = bad.loc[late, c] * 3.0 + 1.0
    b = builder(bad)[0]
    m = (df["date"] <= d0).to_numpy()
    return bool(np.allclose(a[m].to_numpy(float), b[m].to_numpy(float), equal_nan=True, rtol=0, atol=0))


def identity_max(lnF: pd.Series, M: pd.Series, date: pd.Series) -> float:
    """max |среднее ln F по бумагам даты − M_d| (тождество рынка)."""
    return float((lnF.groupby(date).mean() - M.groupby(date).mean()).abs().max())


def perm_ok(perm_fn, z: np.ndarray, grp: np.ndarray, rng: np.random.Generator) -> bool:
    """Перестановка внутри блоков: мультимножество группы сохранено, ≥ 80 % значений групп из ≥ 2 бумаг сменили место."""
    p = perm_fn(z, grp, rng)
    moved = tot = 0
    for g in np.unique(grp):
        m = grp == g
        if not np.allclose(np.sort(p[m]), np.sort(z[m])):
            return False
        if m.sum() >= 2:
            moved += int((p[m] != z[m]).sum())
            tot += int(m.sum())
    return tot == 0 or moved / tot >= 0.8
