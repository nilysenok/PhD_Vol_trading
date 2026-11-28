"""Р5-C7E: правило R на проходе — «2 из 3», ничья → сильное сжатие, валидация в обычной QLIKE М17 на итоге F, S по бумаге на применённом множителе."""
from __future__ import annotations

import numpy as np
import pytest

import t4c7_e_synth as H
from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.t4c7 import lin as LN
from models_v2.gl3v.t4c7 import s_op as S
from models_v2.gl3v.t4c7 import walk as W

LAMS = W.RSpec().lams


def test_decide_two_of_three_and_tie_goes_to_stronger_shrinkage():
    one = {lam: [-1.0, 1.0, 1.0] for lam in LAMS}
    assert PR.decide(one, "blocks", W.RSpec().rule_k, LAMS)[0] == 0.0           # 1 из 3 — отказ θ = 0
    two = {lam: [-1.0, -1.0, 1.0] for lam in LAMS}
    assert PR.decide(two, "blocks", W.RSpec().rule_k, LAMS)[0] == LAMS[0] == 0.1  # ничья по числу блоков — больший λ
    mixed = {0.1: [1.0, 1.0, -1.0], 0.01: [-1.0, -1.0, 1.0], 0.001: [-1.0, -1.0, -1.0]}
    assert PR.decide(mixed, "blocks", 2, LAMS)[0] == 0.001                       # больше блоков с выигрышем — слабое сжатие
    assert W.RSpec().rule_k == 2 and W.RSpec().n_blocks == 3 and W.RSpec().min_pool == 252


def test_rule_one_of_three_mutant_gives_fewer_refusals():
    rows, _ = H.panel(n=520, seed=2, extra_x=2)
    n_off = lambda spec: sum(s.active and s.point is None for s in W.walk(rows, W.Variant("lin", "lin"), spec)[1])  # noqa: E731
    assert n_off(W.RSpec(rule_k=1)) < n_off(W.RSpec())


def indep_gain(rows, T, Vb, lam):
    """Независимый расчёт выигрыша блока: LIN на T, S по бумаге по h на T, обычная QLIKE уровня F, свёртка М17 (среднее по бумагам средних)."""
    lin = LN.LinDesign()
    rT, rV = rows.take(T), rows.take(Vb)
    par = lin.fit(rT, lam)
    hT, hV, lna = lin.h(par, rT), lin.h(par, rV), np.empty(len(Vb))
    for u in np.unique(rV.tk):
        a = hT[rT.tk == u]
        lme = a.max() + np.log(np.mean(np.exp(a - a.max())))
        lna[rV.tk == u] = np.clip(hV[rV.tk == u], a.min(), a.max()) - lme

    def m17(lnf):
        q = rV.y * np.exp(-lnf) + lnf - np.log(rV.y) - 1.0
        return np.mean([q[rV.tk == u].mean() for u in np.unique(rV.tk)]), q.mean()
    return m17(rV.base_ln + lna)[0] - m17(rV.base_ln)[0], m17(rV.base_ln + lna)[1] - m17(rV.base_ln)[1]


def test_block_gain_is_plain_qlike_m17_on_f_not_row_mean(monkeypatch):
    rows, _ = H.panel(nt=3, n=520, h=1, w=0.5, th=(0.3,), drop=0.6, seed=7)       # неравные ряды: М17 ≠ среднему по строкам
    D = H.last_month_starts(rows)[0]
    got, orig = {}, PR.decide
    monkeypatch.setattr(PR, "decide", lambda G, rule, k, lams: got.update(G=G) or orig(G, rule, k, lams))
    W.fit_month(rows, D, H.month_days(rows, D), W.Variant("lin", "lin"))
    _, exp = H.expected_blocks(rows, D)
    sens = []
    for b, (T, Vb) in enumerate(exp):
        for lam in LAMS:
            m, row_mean = indep_gain(rows, T, Vb, lam)
            assert got["G"][lam][b] == pytest.approx(m, abs=1e-10)
            sens.append(abs(m - row_mean))
    assert max(sens) > 1e-4                                                       # тест различает М17 и среднее по строкам


def _trees_case(monkeypatch, shift):
    """_select_trees на заглушках: ln A ядра LIN-части = 0,5, ln A дерева n = shift[n]; y = F⁰ (потеря минимальна при ln A = 0)."""
    rows, _ = H.panel(nt=2, n=520, h=1, w=0.0, seed=8)
    rows = H.mod(rows, np.ones(len(rows.y), bool), y=lambda y: y * 0 + 1.0, base_ln=lambda b: b * 0)
    D = H.last_month_starts(rows)[0]
    P, _ = H.expected_blocks(rows, D)
    bl = W.blocks_of(rows.d, rows.tp, P, W.RSpec())

    class G:
        def fit(self, rT, n, lp, tT):
            return ("trees", n)

    def fake(des, par, rT, rR, tT=None, tR=None):
        return np.full(len(rR.y), shift[par[1]] if isinstance(par, tuple) else 0.5), None, None
    monkeypatch.setattr(W, "_ln_a", fake)
    return W._select_trees(rows, bl, {}, 0.0, LN.LinDesign(), G(), W.RSpec(), None)


@pytest.mark.parametrize("shift,n", [({50: 0.0, 100: 0.0, 200: 0.0}, 50), ({50: 1.0, 100: 0.0, 200: 0.0}, 100), ({50: 1.0, 100: 1.0, 200: 0.0}, 200),
                                      ({50: 0.5, 100: 0.5, 200: 0.5}, 0), ({50: 1.0, 100: 1.0, 200: 1.0}, 0)])
def test_trees_tie_goes_to_fewer_trees_and_no_gain_to_zero_trees(monkeypatch, shift, n):
    got = _trees_case(monkeypatch, shift)
    assert got[0] == n and (got[1] == 3 if n else got[1] == 0)


def test_level_of_applied_multiplier_is_in_snapshot_and_pooled_s_mutant_is_caught(monkeypatch):
    rows, _ = H.panel(nt=3, n=520, h=1, w=0.6, th=(0.35,), seed=9)
    D = H.last_month_starts(rows)[0]
    days = H.month_days(rows, D)
    a, snap = W.fit_month(rows, D, days, W.Variant("lin", "lin"))
    assert snap.point is not None and snap.level_dev <= 1e-12 and np.abs(a).max() > 0.05

    real = S.fit_s

    def pooled(hT, tkT):
        sb = real(hT, np.zeros(len(hT), int))
        t = np.unique(tkT)
        return S.SBounds({u: sb.lo[0] for u in t}, {u: sb.hi[0] for u in t}, {u: sb.lme[0] for u in t})

    monkeypatch.setattr(S, "fit_s", pooled)
    with pytest.raises(RuntimeError, match="mean_T A"):
        W.fit_month(rows, D, days, W.Variant("lin", "lin"))
