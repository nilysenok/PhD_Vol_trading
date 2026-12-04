"""K7: мера, планка, отклонения на руками посчитанном примере; мутант «мера = среднее вместо максимума»; показатели при дробных позициях."""
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import metriki, sverka
from moex_volatility.kontr.chestnyj import krug_mera as km, portfel_e
from moex_volatility.kontr.chestnyj.razbor_k6 import CELI as CELI_K6

KL = km.KL


def primer():
    """Значения: S1 — Шарп +10 %, экспозиция −10 %, просадка −20 % (−7,2 против −6,0); S2 — доходность +3 %, доля прибыльных −5 %; остальное в цель."""
    zn = {(s, k): c for s in ("S1", "S2") for k, c in zip(KL, km.CELI[s])}
    zn[("S1", "sharpe_izbytochnyj")] = 2.2
    zn[("S1", "ekspoziciya_pct")] = 4.1 * 0.9
    zn[("S1", "prosadka_pct")] = -7.2
    zn[("S2", "dohodnost_pct")] = 4.4 * 1.03
    zn[("S2", "pribylnyh_pct")] = 58.8 * 0.95
    zn[("S1/S2", "korrelyaciya")] = 0.0                    # в меру не входит
    return zn


def test_celi_ravny_pravilam_i_razboru_k6():
    assert km.CELI["S1"] == (2.00, 4.3, 4.1, 2.1, -6.0, 57.1) and km.CELI["S2"] == (1.98, 4.4, 3.9, 1.6, -4.8, 58.8)
    for s in ("S1", "S2"):
        for k, c in zip(KL, km.CELI[s]):
            assert CELI_K6[(s, k)] == pytest.approx(c)
    assert sverka.NAPECHATANO[("S1", "sharpe_izbytochnyj")][0] == 2.0


def test_otkloneniya_i_mera_na_rukah():
    o = km.otkloneniya(primer())
    assert len(o) == 12
    assert o[("S1", "sharpe_izbytochnyj")] == pytest.approx(10) and o[("S1", "ekspoziciya_pct")] == pytest.approx(-10)
    assert o[("S1", "prosadka_pct")] == pytest.approx(-20) and o[("S2", "dohodnost_pct")] == pytest.approx(3)
    assert o[("S2", "pribylnyh_pct")] == pytest.approx(-5) and o[("S1", "dohodnost_pct")] == pytest.approx(0)
    assert km.mera(o) == pytest.approx(20)                           # максимум |отклонения|, не среднее (среднее = 4)
    assert km.planka(km.mera(o) - 1e-9) == "±20 %"


def test_mutant_mera_berjot_srednee_vmesto_maksimuma_lovitsya():
    o = km.otkloneniya(primer())
    mutant = lambda otkl: float(np.mean([abs(x) for x in otkl.values()]))
    assert km.mera(o) == pytest.approx(20) and mutant(o) == pytest.approx(4)
    with mock.patch.object(km, "mera", mutant):
        assert km.mera(o) != pytest.approx(20)                       # тест выше падает на мутанте: 4 ≠ 20


def test_korrelyaciya_ne_vhodit_v_meru():
    zn = primer()
    zn[("S1/S2", "korrelyaciya")] = -50.0
    assert km.mera(km.otkloneniya(zn)) == pytest.approx(20)


def test_planki_granitsy():
    assert [km.planka(x) for x in (0, 5.0, 5.0001, 10.0, 10.0001, 20.0, 20.0001, 119.4)] == ["±5 %", "±5 %", "±10 %", "±10 %", "±20 %", "±20 %", "нет", "нет"]


def test_otklonenie_znak_i_modul_celi():
    zn = primer()
    zn[("S1", "prosadka_pct")] = -4.8                                   # просадка меньше цели: (−4,8 − (−6,0))/6 = +20 %
    assert km.otkloneniya(zn)[("S1", "prosadka_pct")] == pytest.approx(20)


# ---- показатели при дробных позициях: известный ответ
def per_odnoj_bumagi(n=10, lr=0.01):
    d = pd.bdate_range("2022-01-03", periods=n)
    return SimpleNamespace(bumagi=["X"], daty=d, idx=[np.arange(n)], lr=[np.full(n, lr)], lo=[np.zeros(n)], lc=[np.zeros(n)],
                           rf=np.zeros(n), kr=np.zeros(n))


P_DROB = np.array([0, .5, .5, 0, 0, -.25, 0, 0, 1, 1], float)


def test_drobnye_pozicii_znachenie_pokazatelej_na_rukah():
    per = per_odnoj_bumagi()
    v, trad = km.pokazateli_strategii(per, [P_DROB], 0)
    c = metriki.KOMISSIYA
    net = np.array([0, .005 - .5 * c, .005, -.5 * c, 0, -.0025 - .25 * c, -.25 * c, 0, .01 - c, .01])      # комиссия на |Δ позиции|
    assert np.allclose(trad, net)
    god = 10 / 252
    assert v[2] == pytest.approx(50.0)                                  # экспозиция = доля дней с позицией ≠ 0 (5 из 10), не mean|p| = 33,5 %
    assert v[3] == pytest.approx(3 / god)                               # три входа из нуля (дни 1, 5, 8)
    assert v[1] == pytest.approx(net.sum() / god * 100)
    assert v[5] == pytest.approx(80.0)                                  # прибыльных дней в позиции: 4 из 5
    assert v[4] == pytest.approx(0.3)                                   # просадка накопленной суммы: 0,00975 → 0,00675
    assert v[0] == pytest.approx(net.mean() * np.sqrt(252) / net.std(ddof=1))     # ставка 0, экспозиция ≤ 1 → Шарп = Шарп net


def test_mutant_ekspoziciya_kak_srednyaya_dolya_pozicii_lovitsya():
    per = per_odnoj_bumagi()
    v, _ = km.pokazateli_strategii(per, [P_DROB], 0)
    assert abs(float(np.mean(np.abs(P_DROB))) * 100 - v[2]) > 10         # 33,5 против 50: тест выше различает


@pytest.mark.parametrize("e", (0, 1, 2))
def test_tselye_pozicii_ravny_portfel_e(e):
    rng = np.random.default_rng(e + 3)
    n, nb = 60, 3
    d = pd.bdate_range("2022-01-03", periods=n)
    per = SimpleNamespace(bumagi=list("ABC"), daty=d, idx=[np.arange(n)] * nb, lr=[rng.normal(0, .02, n) for _ in range(nb)],
                          lo=[rng.normal(0, .01, n) for _ in range(nb)], lc=[rng.normal(0, .01, n) for _ in range(nb)],
                          rf=np.full(n, 1e-4), kr=np.full(n, .1))
    plist = [np.repeat(rng.integers(-1, 2, n // 5), 5).astype(np.int8) for _ in range(nb)]
    a, ta = km.pokazateli_strategii(per, plist, e)
    b, tb = portfel_e.pokazateli_kombinacii(per, plist, e)
    assert np.allclose(a, b, rtol=0, atol=1e-12) and np.allclose(ta, tb)


def test_po_bumagam_vhody_i_sharpe_torg():
    per = per_odnoj_bumagi()
    m = km.po_bumagam(per, {"X": P_DROB}, 0)[0]
    assert m["vhodov_vsego"] == 3 and m["sharpe_torg"] == pytest.approx(metriki.sharpe(np.array(
        [0, .005 - .5 * metriki.KOMISSIYA, .005, -.5 * metriki.KOMISSIYA, 0, -.0025 - .25 * metriki.KOMISSIYA, -.25 * metriki.KOMISSIYA, 0,
         .01 - metriki.KOMISSIYA, .01])))
