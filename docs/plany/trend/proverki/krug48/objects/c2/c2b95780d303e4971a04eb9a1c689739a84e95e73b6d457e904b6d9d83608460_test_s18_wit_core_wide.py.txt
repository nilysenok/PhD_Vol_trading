"""W14-IT, тестировщик: решатель `wit_core.prox_step` на широкой выборке допустимых входов (после исправления дефекта, CARD ↺ 4).
Сетка + случайные: 0 отказов, итераций ≤ 200, совпадение с независимой бисекцией ≤ 1e-11. Быстрая выборка — по умолчанию; полная (сетка ≥ 3000, случайных ≥ 20 000) — `WIT_SLOW=1`. Seeds — 94460–94461."""
import itertools
import os

import numpy as np
import pytest
from scipy.special import expit

import s18_wit_helpers as H

T = H.T
SLOW = os.environ.get("WIT_SLOW") == "1"
UQ = (-5.3, -4, -3, -1, 0, 1, 3, 4, 5.3)
ETA = (0.5, 1, 3, 5, 9, 15, 30)
LR = (-3, -2, -1, -0.5, 0.5, 1, 2, 3)
CC = (-1.5, -0.9, -0.3, 0.3, 0.9, 1.5)


def _run(a, stats):
    u, it, ug = T.prox_step(*a)                      # любое ITSolverError = отказ (тест падает)
    ref = H.ref_u(*a)
    err = abs(u - ref) / max(1.0, abs(u))
    stats["it"], stats["err"], stats["n"] = max(stats["it"], it), max(stats["err"], err), stats["n"] + 1
    assert it <= 200 and err <= 1e-11, (a, u, ref, it, err)


def _grid_inputs():
    full = list(itertools.product(UQ, ETA, LR, CC))
    for uq, eta, lr, c in (full if SLOW else full[::7]):
        yield uq, lr + H.lnf(float(expit(uq)), 0.0, c, 0.0), 0.0, c, 0.0, float(eta)


def test_grid_zero_failures_and_matches_independent_bisection():
    st = dict(it=0, err=0.0, n=0)
    for a in _grid_inputs():
        _run(a, st)
    print("grid n=%d max_it=%d max_err=%.2e" % (st["n"], st["it"], st["err"]))
    assert st["n"] >= (3000 if SLOW else 400)


def test_random_zero_failures_incl_extreme_q_and_ratio_1e100():
    rng, n, st = np.random.default_rng(94460), (20000 if SLOW else 1500), dict(it=0, err=0.0, n=0)
    for t in range(n):
        q = rng.choice([rng.uniform(0.005, 0.995), 0.005, 0.995, rng.uniform(0.005, 0.01), rng.uniform(0.99, 0.995)])
        c = rng.normal(0, 0.5) * (5.0 if rng.random() < 0.05 else 1.0)
        eta = float(np.exp(rng.uniform(np.log(0.5), np.log(30))))
        lr = rng.uniform(-3, 3) if t % 10 else rng.choice([-1, 1]) * rng.uniform(5, np.log(1e100))     # Y/F до 1e±100
        a = (float(np.log(q / (1 - q))), lr + H.lnf(q, 0.0, c, 0.0), 0.0, c, 0.0, eta)
        _run(a, st)
    print("random n=%d max_it=%d max_err=%.2e" % (st["n"], st["it"], st["err"]))
