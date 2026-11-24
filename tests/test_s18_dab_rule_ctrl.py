"""AB, Т-А2: контроли AB-a, AB-b, AB-c в `dab_rule` — общий пул, n_inf, метка, строки S; обнуления; AB-c только на S; оценка оптимальна на независимой цели `Ref.f` (CARD разд. 3, 4, 9 «контроли», GATES_KA2 G7).
Реальная RV не читается; игрушка (MIN_POOL = 20); мутанты — копии `dab_rule.py` в scratchpad."""
from __future__ import annotations

import numpy as np
import pytest
import s18_dab_rule_helpers as X

from models_v2.s18 import dab_rule as R

guard = X.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
SHARED = ("n_pool", "n_inf", "active", "refit", "top", "F_A", "RG", "d", "t_plus", "rv", "W9", "DRe")
ZERO = {"AB-j": ("c_hat",), "AB-a": ("b_hat", "c_hat"), "AB-b": ("a_hat", "c_hat"), "AB-c": ("a_hat", "b_hat")}


def ref_min(Ref, kind: str, P, Y, om) -> float:
    """Минимум независимой цели по сетке (1-D: 201 точка, 2-D: 41 × 41)."""
    bd = {"j": (-1, 1), "a": (-1, 1), "b": (-1, 1), "c": (-0.5, 0.5)}[kind]
    g = np.linspace(*bd, 201 if kind != "j" else 41)
    pts = [[x] for x in g] if kind != "j" else [[a, b] for a in g for b in g]
    return min(Ref.f(kind, x, P, Y, om) for x in pts)


def scen_ctrl(mod) -> None:
    W = X.world()
    Ms, Ref, D = W["Ms"], W["Ref"], W["D"]
    with X.mp():
        fr = mod.build(W["d"], W["tp"], W["Y"], Ms, ref=D)
    assert mod.series_bad(fr, D) == [], "честные ряды: series_bad"
    for i in R.IDS:
        for c in SHARED:
            assert fr[i][c].equals(fr["AB-j"][c]), "%s: %s ≠ AB-j (общий пул, строки, метка)" % (i, c)
        for c in ZERO[i]:
            assert not fr[i][c].to_numpy().any(), "%s: %s ≠ 0" % (i, c)
        assert fr[i].groupby("refit")[["a_hat", "b_hat", "c_hat", "omega_a", "omega_b", "omega_c"]].nunique(dropna=False).max().max() == 1, "оценки постоянны в месяце"
    S = fr["AB-j"]["active"].to_numpy(bool) & Ref.inf
    c = fr["AB-c"]
    ab = (c["src"] == "AB").to_numpy()
    assert ab.sum() > 0 and (ab <= S).all() and not ab[~S].any(), "AB-c: src = AB только на S"
    assert c["F"].to_numpy()[ab].tobytes() == (c["RG"].to_numpy() * np.exp(c["c_hat"].to_numpy()))[ab].tobytes(), "AB-c: F = RG·exp(ĉ) на src = AB"
    assert c["F"].to_numpy()[~ab].tobytes() == c["RG"].to_numpy()[~ab].tobytes(), "AB-c: вне src = AB F = RG"
    assert (c["c_hat"].abs() <= 0.5).all() and (c["a_hat"].abs() <= 1).all() and (fr["AB-j"][["a_hat", "b_hat"]].abs() <= 1).all().all(), "пределы"


def scen_optimal(mod) -> None:
    """Оценка каждого ряда в каждом AB-месяце: цель `Ref.f` (независимая; пул t⁺ ≤ D, ω по Ref) не выше минимума по сетке — контроль обязан оценивать на том же пуле, что AB-j."""
    W = X.world()
    Ms, Ref, Y = W["Ms"], W["Ref"], W["Y"]
    with X.mp():
        fr = mod.build(W["d"], W["tp"], W["Y"], Ms, kinds=R.IDS)
    for i, kind in zip(R.IDS, "jabc"):
        for m in (m for m in Ms if m["act"]):
            P, row = Ref.pool(m["k"]), fr[i].iloc[m["a0"]]
            om = Ref.omega(P)
            x = [row["a_hat"], row["b_hat"]] if kind == "j" else [row[{"a": "a_hat", "b": "b_hat", "c": "c_hat"}[kind]]]
            f_hat, f_min = Ref.f(kind, x, P, Y, om), ref_min(Ref, kind, P, Y, om)
            assert f_hat <= f_min + 1e-9, "%s месяц %d: f(оценка) %.12g > минимум сетки %.12g" % (i, m["k"], f_hat, f_min)


def test_controls_honest():
    scen_ctrl(R)


def test_optimal_honest():
    scen_optimal(R)


def test_controls_are_not_degenerate():
    """Контроли различимы: a_hat AB-a ≠ a_hat AB-j в части месяцев, b_hat AB-b ≠ b_hat AB-j, ĉ ≠ 0 (игрушка несёт эффект)."""
    fr = X.world()["fr"]
    assert (fr["AB-a"]["a_hat"] != fr["AB-j"]["a_hat"]).any() and (fr["AB-b"]["b_hat"] != fr["AB-j"]["b_hat"]).any() and (fr["AB-c"]["c_hat"] != 0).any()


MUT = [
    ("ctrl_c_on_all_rows", scen_ctrl, [('upd = S & (cc != 0) if kind == "c"', 'upd = act & (cc != 0) if kind == "c"')]),
    ("ctrl_a_has_b", scen_ctrl, [('"a": (x[0], 0.0, 0.0)', '"a": (x[0], x[0], 0.0)')]),
    ("ctrl_b_has_a", scen_ctrl, [('"b": (0.0, x[0], 0.0)', '"b": (x[0], x[0], 0.0)')]),
    ("ctrl_c_has_a", scen_ctrl, [('"c": (0.0, 0.0, x[0])', '"c": (x[0], 0.0, x[0])')]),
    ("ctrl_other_pool_a", scen_optimal, [("pr = C.problem(M2, k, rv, top)", 'pr = C.problem(M2 if kind != "a" else Ms[:k] + [dict(Ms[k], P=Ms[k]["P"][::2])] + Ms[k + 1:], k, rv, top)')]),
    ("ctrl_other_pool_c", scen_optimal, [("pr = C.problem(M2, k, rv, top)", 'pr = C.problem(M2 if kind != "c" else Ms[:k] + [dict(Ms[k], P=Ms[k]["P"][::2])] + Ms[k + 1:], k, rv, top)')]),
    ("ctrl_j_swapped", scen_optimal, [('"j": (x[0], x[-1], 0.0)', '"j": (x[-1], x[0], 0.0)')]),
    ("ctrl_n_inf_other_for_b", scen_ctrl, [('n_inf = int(c["inf"][P].sum())', 'n_inf = int(c["inf"][P].sum()) + (kind == "b")')]),
]


@pytest.mark.parametrize("tag,scen,pairs", MUT, ids=[m[0] for m in MUT])
def test_mutant_caught(tag, scen, pairs):
    X.caught(scen, pairs, tag)
