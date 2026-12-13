"""Тестировщик C7, лист T: правило R на проходе (`walk._select_lin/_select_trees`, `proc_r.decide`) и валидация. Мутанты карточек: h1 № 3, 4, 5; h5 № 4, 5, 26 (часть про GBM против LIN);
h22 № 4, 5, 6. Выигрыши блоков заданы заглушкой `_ln_a` (y = F⁰·e^0,3: поправка +0,3 выигрывает у ядра, −0,3 проигрывает) — исход каждого блока известен заранее."""
from __future__ import annotations

import numpy as np
import pytest

import t4c7_e_synth as H
import test_gl3v_t4c7_t_mut as MU
from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.common.proc_r_loss import ell as QLIKE
from models_v2.gl3v.t4c7 import lin as LN
from models_v2.gl3v.t4c7 import walk as W

LAMS = W.RSpec().lams
TREES = W.RSpec().trees


def setup(h):
    rows, _ = H.panel(nt=2, n=520, h=h, w=0.0, seed=8)
    rows = H.mod(rows, np.ones(len(rows.y), bool), y=lambda y: y * 0 + np.exp(0.3), base_ln=lambda b: b * 0)
    D = H.last_month_starts(rows)[0]
    spec = W.RSpec(embargo=h)
    return rows, spec, W.blocks_of(rows.d, rows.tp, W.closed(rows.tp, D), spec)


class StubLin:
    def fit(self, rT, lam):
        return ("lin", lam)


def scripted_lin(h, wins):
    """wins: λ -> множество индексов блоков, где поправка выигрывает. -> выбранный ключ `_select_lin`."""
    rows, spec, bl = setup(h)
    first = {str(rows.tp[V].min()): b for b, (_, V) in enumerate(bl)}.__getitem__

    def fake(des, par, rT, rR, tT=None, tR=None):
        win = first(str(rR.tp.min())) in wins[par[1]]
        return np.full(len(rR.y), 0.3 if win else -0.3), None, None
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(W, "_ln_a", fake)
        return W._select_lin(rows, bl, StubLin(), LAMS, lambda x: x, spec)[0]


def all_lams(blocks):
    return {lam: set(blocks) for lam in LAMS}


@pytest.mark.parametrize("h", [1, 5, 22])
def test_t05_rule_two_of_three_and_theta_zero_h1_n4_n5_h5_n5_h22_n5_n6(h):
    """Честно: 0 или 1 победный блок → θ = 0 (ключ 0,0), 2 из 3 → допущено; ничья по блокам → более сильное сжатие; больше блоков → слабое.
    Мутанты: «1 из 3»; ничья → слабое сжатие; θ = 0 нет в сетке (отказ заменён самой слабой точкой)."""
    def check():
        assert scripted_lin(h, all_lams(())) == 0.0 and scripted_lin(h, all_lams((0,))) == 0.0 and scripted_lin(h, all_lams((2,))) == 0.0
        assert scripted_lin(h, all_lams((0, 1))) == LAMS[0] == 0.1 and scripted_lin(h, all_lams((0, 1, 2))) == 0.1
        assert scripted_lin(h, {0.1: {0}, 0.01: {0, 1}, 0.001: {0, 1, 2}}) == 0.001
    MU.caught(check, (W, "_select_lin", ("spec.rule_k", "1")))
    MU.caught(check, (PR, "decide", ("(max(l for l in ok", "(min(l for l in ok")))
    MU.caught(check, (PR, "decide", ("if ok else 0.0)", "if ok else lams[-1])")))


def scripted_trees(h, lin_shift, tree_shift, ref_is_lin=True):
    """Выбор числа деревьев: LIN-часть даёт ln A = lin_shift, дерево n — tree_shift[n]. -> (деревьев, число блоков с выигрышем)."""
    rows, spec, bl = setup(h)

    class G:
        def fit(self, rT, n, lp, tT):
            return ("trees", n)

    def fake(des, par, rT, rR, tT=None, tR=None):
        return np.full(len(rR.y), tree_shift[par[1]] if isinstance(par, tuple) and par[0] == "trees" else lin_shift), None, None
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(W, "_ln_a", fake)
        return W._select_trees(rows, bl, {(b, 0.1): ("lin", 0.1) for b in range(3)}, 0.1, LN.LinDesign(), G(), spec, None)[:2]


@pytest.mark.parametrize("h", [1, 5])
def test_t06_trees_zero_in_grid_and_gain_is_against_lin_h1_n4_h5_n5_n26(h):
    """Честно: нет выигрыша у LIN → 0 деревьев (= LIN, П2); выигрыш деревьев меряется против LIN, а не против θ = 0.
    Мутанты: 0 деревьев нет в сетке (отказ → 50); база выигрыша — θ = 0 («GBM принят без победы над LIN»)."""
    def check():
        assert scripted_trees(h, 0.3, {50: 0.3, 100: 0.3, 200: 0.3}) == (0, 0)             # ровно как LIN: победы нет
        assert scripted_trees(h, 0.3, {50: -0.3, 100: -0.3, 200: -0.3}) == (0, 0)          # деревья хуже LIN
        assert scripted_trees(h, -0.3, {50: 0.3, 100: 0.3, 200: 0.3}) == (50, 3)           # у LIN плохо, у деревьев выигрыш, ничья → меньше деревьев
        assert scripted_trees(h, -0.3, {50: -0.3, 100: 0.3, 200: 0.3}) == (100, 3)
    MU.caught(check, (W, "_select_trees", (".get(key, 0)", ".get(key, TREES[-1])")), )
    MU.caught(check, (W, "_select_trees", ("ref = _qv(rV, _ln_a(lin, lp, rT, rV)[0])", "ref = _qv(rV)")))


@pytest.mark.parametrize("h", [1, 5, 22])
def test_t07_validation_is_plain_qlike_m17_not_rho_kappa_h1_n3_h5_n4_h22_n4(h):
    """Выигрыш блока = М17-свёртка обычной QLIKE на F = F⁰·A (независимый расчёт, толстый хвост цели). Мутант: потеря обрезана (как ρ_κ у robust-цели)."""
    rows, _ = H.panel(nt=3, n=520, h=h, w=0.5, th=(0.3,), seed=7, drop=0.5)
    rows = H.mod(rows, np.arange(len(rows.y)) % 17 == 0, y=lambda y: y * 40.0)             # выбросы цели: обрезка видна
    D = H.last_month_starts(rows)[0]
    spec = W.RSpec(embargo=h)

    def check():
        P = W.closed(rows.tp, D)
        bl = W.blocks_of(rows.d, rows.tp, P, spec)
        lin = LN.LinDesign()
        _, _, G, fits = W._select_lin(rows, bl, lin, LAMS, lambda x: x, spec)
        for b, (T, Vb) in enumerate(bl):
            rT, rV = rows.take(T), rows.take(Vb)
            for lam in LAMS:
                lna = W._ln_a(lin, fits[b, lam], rT, rV)[0]
                plain = lambda f: np.mean([QLIKE(rV.y, f)[rV.tk == u].mean() for u in np.unique(rV.tk)])  # noqa: E731
                assert G[lam][b] == pytest.approx(plain(rV.base_ln + lna) - plain(rV.base_ln), abs=1e-10)
    MU.caught(check, (W, "m17", ("q, tk = QLIKE(y, lnf), np.asarray(tk)", "q, tk = np.minimum(QLIKE(y, lnf), 0.01), np.asarray(tk)")))
    MU.caught(check, (W, "m17", ("np.mean([q[tk == u].mean() for u in np.unique(tk)])", "np.mean(q)")))     # свёртка по строкам вместо М17
