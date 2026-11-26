"""T1-T: разложение Шепли (М-10) и контроли перестановкой меток бумаг (К3b, К5a; М-17). Известные ответы и мутанты."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t1_helpers import caught, mutant, real

ON3 = {"K1": "K1", "K2": "K2", "K3": "K3f"}


def _v3() -> dict:
    """Игра с известным разложением: v = 10[K1] + 4[K2] + 2[K3] + 6[K1∧K2]; v(∅) = 0. Шепли: 13, 7, 2; v(N) = 22."""
    out = {}
    for r in range(4):
        for sub in itertools.combinations(ON3, r):
            s = set(sub)
            out[frozenset(sub)] = 10 * ("K1" in s) + 4 * ("K2" in s) + 2 * ("K3" in s) + 6 * ({"K1", "K2"} <= s)
    return out


def _run(S, v, on, h=5):
    S.values = lambda on_, h_: (v, {})
    return S.shapley(on, h)


def check_known(S) -> None:
    df, _ = _run(S, _v3(), ON3)
    assert np.allclose(df["shapley"], [13, 7, 2]) and list(df["stage"]) == ["K1", "K2", "K3"]
    assert df.attrs["final"] == 22 and abs(df["shapley"].sum() - 22) < 1e-12, "Σ вкладов Шепли ≠ изм FINAL"
    assert np.allclose(df["leave_one_out"], [16, 10, 2]) and np.allclose(df["single_vs_K0"], [10, 4, 2])
    assert (df["cells"] == 8).all(), "ячеек должно быть 2^m"


def check_efficiency_random(S) -> None:
    rng = np.random.default_rng(4)
    on = {f"K{i}": f"v{i}" for i in range(1, 5)}
    v = {frozenset(sub): (0.0 if not sub else float(rng.normal())) for r in range(5) for sub in itertools.combinations(on, r)}
    df, _ = _run(S, v, on)
    assert abs(df["shapley"].sum() - v[frozenset(on)]) < 1e-12, "эффективность: Σφ = v(N) − v(∅) (ступень выпала из факториала?)"
    assert (df["cells"] == 16).all()


def test_shapley_honest():
    S = real("shapley")
    old = S.values
    try:
        check_known(S)
        check_efficiency_random(S)
    finally:
        S.values = old


SH_MUT = [
    ("weight_factorial_m_minus_r", (("math.factorial(m - r - 1)", "math.factorial(m - r)"),), (check_known, check_efficiency_random)),
    ("coalitions_skip_largest", (("for r in range(m):", "for r in range(m - 1):"),), (check_known, check_efficiency_random)),
    ("marginal_without_s", (("v[frozenset(sub) | {s}] - v[frozenset(sub)]", "v[frozenset(sub) | {s}]"),), (check_known,)),
    ("cells_not_power_of_two", (('"cells": 2 ** m', '"cells": 2 * m'),), (check_known,)),
]


@pytest.mark.parametrize("tag,repl,chks", SH_MUT, ids=[m[0] for m in SH_MUT])
def test_shapley_mutants_caught(tag, repl, chks):
    S = mutant("shapley", *repl, tag="sh_" + tag)
    for c in chks:
        assert caught(c, S), f"мутант {tag} не пойман {c.__name__}"


def _csv(tmp, sh, final, cells=8):
    pd.DataFrame({"h": [5] * 3, "stage": ["K1", "K2", "K3"], "shapley": sh, "final_vs_K0": [final] * 3,
                  "cells": [cells] * 3}).to_csv(tmp / "phaseC_shapley.csv", index=False)


def check_shapley_ok(C, tmp) -> None:
    C.DOCS = tmp
    _csv(tmp, [13, 7, 2], 22)
    assert C.shapley_ok(), "честная таблица отвергнута"
    _csv(tmp, [13, 7, 2.5], 22)
    assert not C.shapley_ok(), "Σ вкладов Шепли ≠ изм FINAL пропущено"
    _csv(tmp, [13, 7, 2], 22, cells=4)
    assert not C.shapley_ok(), "число ячеек ≠ 2^m пропущено"


def test_check_shapley_ok(tmp_path):
    C = real("check")
    old = C.DOCS
    try:
        check_shapley_ok(C, tmp_path)
    finally:
        C.DOCS = old


def test_check_shapley_ok_mutants_caught(tmp_path):
    for tag, repl in (("tol_one", (("< 1e-9", "< 1.0"),)), ("cells_ignored", (('(g["m"] == 2 ** g["n"])', '(g["m"] > 0)'),))):
        C = mutant("check", *repl, tag="chk_" + tag)
        assert caught(check_shapley_ok, C, tmp_path), f"мутант {tag} не пойман"


# ---- перестановочный контроль -------------------------------------------------------------------------------------
K = 17


def _mats(const: bool = False):
    M = np.full((K, K), 2.0)
    np.fill_diagonal(M, 1.0)
    M = np.ones((K, K)) if const else M
    return [M.copy(), M.copy()], [K, K]


def check_perm(P) -> None:
    mats, ns = _mats()
    obs = float(np.mean([np.trace(M) / n for M, n in zip(mats, ns)]))
    assert obs == 1.0
    mean_perm, p = P._p_value(mats, ns, obs)
    assert abs(mean_perm - 33 / 17) < 0.05, "среднее по перестановкам: матрица M[i, π(i)], π — случайная (без перестановки = obs)"
    assert p == pytest.approx(1 / 1001), "p по перестановкам: (1 + #{d1_perm ≤ obs})/(N + 1)"
    assert P._p_value(mats, ns, obs) == (mean_perm, p), "seed 20261126: результат воспроизводим"
    cm, cn = _mats(const=True)
    assert P._p_value(cm, cn, 1.0)[1] == 1.0, "все перестановки неотличимы ⇒ p = 1"


def test_perm_honest():
    check_perm(real("perm"))


P_MUT = [
    ("no_permutation", (("perms = np.array([rng.permutation(k) for _ in range(NPERM)])",
                         "perms = np.array([np.arange(k) for _ in range(NPERM)])"),)),
    ("wrong_direction", (("(d1 <= d1_obs)", "(d1 >= d1_obs)"),)),
    ("no_plus_one", (("(1 + (d1 <= d1_obs).sum()) / (NPERM + 1)", "((d1 <= d1_obs).sum()) / (NPERM + 1)"),)),
    ("no_seed", (("np.random.default_rng(SEED)", "np.random.default_rng()"),)),
    ("wrong_nperm", (("NPERM, SEED = 1000,", "NPERM, SEED = 100,"),)),
]


@pytest.mark.parametrize("tag,repl", P_MUT, ids=[m[0] for m in P_MUT])
def test_perm_mutants_caught(tag, repl):
    assert caught(check_perm, mutant("perm", *repl, tag="perm_" + tag)), f"мутант {tag} не пойман"


def test_perm_constants_declared():
    P = real("perm")
    assert (P.NPERM, P.SEED) == (1000, 20261126) and math.isfinite(P.SEED)
