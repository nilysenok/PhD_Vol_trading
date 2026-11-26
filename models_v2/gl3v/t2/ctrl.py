"""Контроли T2: K-a (безусловное среднее RV обучающих пар бумаги), K-b (циклический сдвиг признаков бумаги, 30 перестановок)."""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t2 import core, steps
from models_v2.gl3v.t2.spec import Spec

LAGS = (252, 750)
N_PERM = 30


def k_a(ctx) -> pd.DataFrame:
    """F = среднее RV_{t+h} обучающих пар бумаги (t⁺ ≤ 31.12.(Y−1)); без признаков (QLIKE-оптимальная константа)."""
    t, valid = ctx.target("abs")
    fr = []
    for Y in core.YEARS:
        te = ctx.test(Y, valid)
        tr = ctx.full(Y, valid)
        mu = pd.Series(ctx.y[tr]).groupby(ctx.ticker[tr]).mean()
        f = pd.Series(ctx.ticker[te]).map(mu).to_numpy()
        assert np.isfinite(f).all() and (f > 0).all()
        fr.append(pd.DataFrame({"date": ctx.date[te], "ticker": ctx.ticker[te], "step": Y, "y": ctx.y[te], "F0": f, "F": f,
                                "trees": 0, "seed": 42}))
    return pd.concat(fr, ignore_index=True)


def shifted(ctx, lags: dict):
    """Копия контекста: признаки каждой бумаги циклически сдвинуты на lag строк (по порядку дат бумаги), цели и даты прежние."""
    c = copy.copy(ctx)
    X = ctx.X.copy()
    for tk, lag in lags.items():
        idx = np.flatnonzero(ctx.ticker == tk)
        idx = idx[np.argsort(ctx.date[idx], kind="stable")]
        X[idx] = ctx.X[np.roll(idx, int(lag))]
    c.X = X
    c.key = f"{ctx.key}|shift|{hashlib.sha256(json.dumps(sorted((k, int(v)) for k, v in lags.items())).encode() + np.ascontiguousarray(X).tobytes()).hexdigest()}"
    return c


def draw_lags(ctx, perm: int) -> dict:
    """Один лаг 252–750 на бумагу и перестановку (rng по номеру перестановки — воспроизводимо)."""
    rng = np.random.default_rng(10_000 + perm)
    return {tk: int(rng.integers(LAGS[0], LAGS[1] + 1)) for tk in sorted(set(ctx.ticker))}


def perm_d1(ctx, sp: Spec, perm: int, trees: dict, hps: dict, factors: dict) -> float:
    """D1_dev ряда с признаками, сдвинутыми по перестановке; HP, число деревьев и множитель уровня — из несдвинутого прогона."""
    c = shifted(ctx, draw_lags(ctx, perm))
    fr = []
    for Y in core.YEARS:
        r = steps.step(c, sp, Y, 42, hp=hps[Y], n_fixed=trees[Y])
        i = r["idx"]
        fr.append(pd.DataFrame({"date": ctx.date[i], "ticker": ctx.ticker[i], "rv": ctx.y[i], "f": r["F0"] * factors[Y]}))
    L = evalq.align({"m": pd.concat(fr, ignore_index=True)})
    return float(evalq.d1(L, ["m"], core.YEARS)["m"])


def p_value(d1_obs: float, d1_perm: list) -> float:
    """p = (1 + число перестановок с D1 не хуже наблюдаемого)/(N+1); «не хуже» — D1 ≤ наблюдаемого."""
    return (1.0 + sum(1 for v in d1_perm if v <= d1_obs)) / (len(d1_perm) + 1.0)
