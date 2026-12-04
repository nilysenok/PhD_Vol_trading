"""K6: формулы трёх исполнений и агрегаты ячейки — синтетика с ответом, посчитанным руками. Мутант: «закрытие d+1 считается как закрытие d»."""
import numpy as np
import pytest

from moex_volatility.kontr import metriki
from moex_volatility.kontr.chestnyj import tri_ispolneniya as isp
from moex_volatility.kontr.chestnyj import sverka_kuba

# Ряд из 6 баров. Логарифмы цен — «круглые»: ln C = [0; .1; .3; .2; .5; .4], ln O = [0; .05; .25; .25; .4; .45].
LC = np.array([0.0, 0.1, 0.3, 0.2, 0.5, 0.4])
LO = np.array([0.0, 0.05, 0.25, 0.25, 0.4, 0.45])
CL, OP = np.exp(LC), np.exp(LO)
P = np.array([0.0, 1.0, 1.0, 0.0, -1.0, 0.0])
C = 0.01
# Руками: lr = ln(C[d+1]/C[d]) = [.1,.2,-.1,.3,-.1,0]; lo = ln(O[d+1]/C[d]) = [.05,.15,-.05,.2,-.05,0]; lc = ln(C[d+1]/O[d+1]) = [.05,.05,-.05,.1,-.05,0]
# комиссия |p[d]-p[d-1]|·0,01 = [0,.01,0,.01,.01,.01]
NET = {0: [0.0, 0.19, -0.10, -0.01, 0.09, -0.01],     # p[d]·lr
       1: [0.0, 0.04, -0.10, 0.19, 0.04, -0.01],      # p[d-1]·lo + p[d]·lc
       2: [0.0, -0.01, -0.10, 0.29, -0.01, -0.01]}    # p[d-1]·lr


def ceny():
    lr = np.zeros(6)
    lr[:-1] = np.log(CL[1:] / CL[:-1])
    lo, lc = isp.ceny_otkrytie(OP, CL)
    return lr, lo, lc


def test_ceny_ruchnye():
    lr, lo, lc = ceny()
    assert np.allclose(lr, [.1, .2, -.1, .3, -.1, 0]) and np.allclose(lo, [.05, .15, -.05, .2, -.05, 0])
    assert np.allclose(lc, [.05, .05, -.05, .1, -.05, 0])


def ruchnoj_otvet_verny(chistaya):
    lr, lo, lc = ceny()
    return all(np.allclose(chistaya(P, e, lr, lo, lc, C), NET[e], atol=1e-12) for e in range(3))


def test_tri_ispolneniya_po_ruchnomu_otvetu():
    assert ruchnoj_otvet_verny(isp.chistaya)


def test_mutant_zakrytie_d1_kak_zakrytie_d_lovitsya():
    def mutant(p, e, lr, lo, lc, comm):
        return isp.chistaya(p, 0 if e == 2 else e, lr, lo, lc, comm)
    assert not ruchnoj_otvet_verny(mutant)


def test_mutant_komissiya_ne_toj_stroki_lovitsya():
    def mutant(p, e, lr, lo, lc, comm):
        return isp.valovaya(p, e, lr, lo, lc) - np.abs(isp.sdvig(p) - isp.sdvig(isp.sdvig(p))) * comm
    assert not ruchnoj_otvet_verny(mutant)


def test_zakrytie_d_ravno_metriki_chistaya():
    rng = np.random.default_rng(5)
    p = rng.integers(-1, 2, 300).astype(float)
    lr = rng.normal(0, .02, 300)
    assert np.array_equal(isp.chistaya(p, 0, lr, lr, lr, 0.0005), metriki.chistaya(p, p * lr, 0.0005))


def test_yacheyka_zakrytie_d_ruchnaya():
    lr, lo, lc = ceny()
    net = isp.chistaya(P, 0, lr, lo, lc, C)[None]
    y = isp.yacheyki(net, isp.v_pozicii(P, 0)[None], [(0, 6)])[0, 0]
    ozhid = dict(n=6, S=0.16, S2=0.0544, dni_poz=3, vhody=2, vhod_pervaya=0, dni_pribyl=2, prosadka=0.11, net_posl=-0.01)
    for pole, v in ozhid.items():
        assert y[isp.POLYA.index(pole)] == pytest.approx(v, abs=1e-12), pole


def test_v_pozicii_i_vhody_dlya_otkrytiya_i_zakrytiya_d1():
    # q(e=1) = p[d], а если он 0 — p[d-1]: [0,1,1,1,-1,-1]; q(e=2) = p[d-1]: [0,0,1,1,0,-1]
    assert list(isp.v_pozicii(P, 1)) == [0, 1, 1, 1, -1, -1]
    assert list(isp.v_pozicii(P, 2)) == [0, 0, 1, 1, 0, -1]
    assert list(isp.v_pozicii(P, 0)) == list(P)


@pytest.mark.parametrize("e", (0, 1, 2))
@pytest.mark.parametrize("c", isp.KOMISSII)
def test_pryamoj_raschet_ravnen_vektornomu(e, c):
    """Независимая реализация (цикл по дням, логарифмы из open/close) совпадает с векторной на случайных позициях и ценах."""
    rng = np.random.default_rng(11 + e)
    n = 400
    cl = 100 * np.exp(np.cumsum(rng.normal(0, .02, n)))
    op = cl * np.exp(rng.normal(0, .005, n))
    lr = np.zeros(n)
    lr[:-1] = np.log(cl[1:] / cl[:-1])
    lo, lc = isp.ceny_otkrytie(op, cl)
    p = np.repeat(rng.integers(-1, 2, 80), 5)[:n].astype(float)
    gran = [(30, 150), (150, 300)]
    net = isp.chistaya(p, e, lr, lo, lc, c)[None]
    y = isp.yacheyki(net, isp.v_pozicii(p, e)[None], gran)[0]
    for g, (a, b) in enumerate(gran):
        assert np.allclose(sverka_kuba.pryamo(p, op, cl, a, b, e, c), y[g], rtol=1e-9, atol=1e-12)


def test_sharpe_iz_summ_ravno_metriki_i_nol_pri_nulevom_razbroske():
    rng = np.random.default_rng(2)
    x = rng.normal(0.001, 0.01, 500)
    assert isp.sharpe_iz_summ(len(x), x.sum(), (x * x).sum()) == pytest.approx(metriki.sharpe(x), rel=1e-9)
    assert isp.sharpe_iz_summ(250, 0.0, 0.0) == 0.0          # позиции не было
    assert isp.sharpe_iz_summ(0, 0.0, 0.0) == 0.0            # пустая лента
