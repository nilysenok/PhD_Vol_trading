"""IV-SYN, тестировщик: правило выбора λ (S_IV_SPEC разд. 5; мутация IV-M13, Y.G1; классы № 164/182).
`iv_walk.decide` обязан совпасть с `r_walk.decide(G, "blocks")` на сетке `r_loss.GRID` (1000 случайных G); мутанты ловятся."""
import numpy as np
import pytest

from models_v2.s18 import iv_walk as IW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

GRID = RL.GRID


def random_gs(n=1000, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        if i % 2:   # дискретные значения: много ничьих по w и нулей (строгое G < 0)
            G = {lam: [float(v) for v in rng.choice([-1.0, 0.0, 1.0], 3)] for lam in GRID}
        else:
            G = {lam: [float(v) for v in rng.standard_normal(3)] for lam in GRID}
        out.append(G)
    return out


def same_as_reference(fn, gs) -> bool:
    for G in gs:
        lam, w = fn(G, GRID)
        rl, rw = RW.decide(G, "blocks")
        if lam != rl or {k: int(w[k]) for k in GRID} != {k: int(rw[k]) for k in GRID}:
            return False
    return True


GS = random_gs()


def test_decide_equals_r_walk_decide_on_1000_random_g():
    assert len(GS) == 1000 and same_as_reference(IW.decide, GS)


def test_known_answers_tie_larger_lambda_and_nothing_admitted_gives_zero():
    a, b, c = GRID
    tie = {a: [-1.0, -1.0, 1.0], b: [-1.0, -1.0, 1.0], c: [1.0, 1.0, 1.0]}
    assert IW.decide(tie, GRID)[0] == max(a, b)          # ничья по w — больший λ
    none = {k: [-1.0, 1.0, 1.0] for k in GRID}           # w = 1 < 2 — не допущено
    assert IW.decide(none, GRID)[0] == 0.0
    zero = {k: [0.0, 0.0, -1.0] for k in GRID}           # G = 0 не считается выигрышем (строго < 0)
    assert IW.decide(zero, GRID)[0] == 0.0
    best = {a: [-1.0, -1.0, 1.0], b: [-1.0, -1.0, -1.0], c: [1.0, 1.0, 1.0]}
    assert IW.decide(best, GRID)[0] == b                 # argmax w


# ---- мутанты (IV-M13): каждый обязан расходиться с эталоном ----

def _w(G):
    return {k: sum(g < 0 for g in G[k]) for k in GRID}


def mut_one_of_three(G, lams):
    w = _w(G)
    ok = [k for k in GRID if w[k] >= 1]
    return (max(k for k in ok if w[k] == max(w[j] for j in ok)) if ok else 0.0), w


def mut_tie_smaller(G, lams):
    w = _w(G)
    ok = [k for k in GRID if w[k] >= 2]
    return (min(k for k in ok if w[k] == max(w[j] for j in ok)) if ok else 0.0), w


def mut_no_zero(G, lams):
    w = _w(G)
    return max(GRID, key=lambda k: (w[k], k)), w


def mut_mean_g(G, lams):
    m = {k: float(np.mean(G[k])) for k in GRID}
    best = min(m, key=m.get)
    return (best if m[best] < 0 else 0.0), _w(G)


def mut_nonstrict(G, lams):
    w = {k: sum(g <= 0 for g in G[k]) for k in GRID}
    ok = [k for k in GRID if w[k] >= 2]
    return (max(k for k in ok if w[k] == max(w[j] for j in ok)) if ok else 0.0), w


@pytest.mark.parametrize("mut", [mut_one_of_three, mut_tie_smaller, mut_no_zero, mut_mean_g, mut_nonstrict])
def test_mutation_decide_is_caught(mut):
    assert not same_as_reference(mut, GS)


def test_mutation_swapped_into_iv_walk_is_caught(monkeypatch):
    monkeypatch.setattr(IW, "decide", mut_tie_smaller)
    assert not same_as_reference(IW.decide, GS)
