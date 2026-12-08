"""K60, `razryv_otkr.sklonnost`: ρ(D) — корреляция Пирсона разрыва g и движения дня v по `okno` дням D−okno … D−1 (день D не входит); меньше `okno` пар либо нулевая дисперсия — сделки нет;
сделка (обеих сторон) при ρ ≤ `maks` (граница включена). Известный ответ: v = k · g даёт ρ = −1 (k < 0) либо +1; независимая формула — цикл `np.corrcoef`."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k60 as H
from moex_volatility.kontr.pravila import sklonnost as sk, vnutridnevnye as vn


def p(maks, okno=20):
    return H.pravila(sklonnost={"okno": okno, "maks": maks})


def ryad(dni):
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    return vh, vn.Dni(vh)


@pytest.mark.parametrize("okno", [20, 30])
def test_ro_raven_nezavisimoj_formule_cikla(okno):
    g, v = H.seriya_gv(70, seed=5)
    vh, d = ryad(H.dni_gv(g, v)[0])
    ro = sk.rho(vh, d, okno)
    for k in range(len(g) + 1):
        if k <= okno:
            assert np.isnan(ro[k]), k                                                    # меньше okno пар: день 0 без разрыва
        else:
            assert ro[k] == pytest.approx(np.corrcoef(g[k - okno:k], v[k - okno:k])[0, 1], abs=1e-9), k


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("k,maks,est", [(-0.7, 0.0, True), (-0.7, -0.5, True), (-0.7, -0.99, True), (0.7, 0.0, False), (0.7, -0.5, False), (0.7, 0.99, False)])
def test_izvestnyj_otvet_ro_minus_odin_i_plyus_odin(e, k, maks, est):
    """v = k · g: ρ = −1 (k < 0) либо +1 — длинная сделка (разрыв вниз) есть, только если ρ ≤ maks."""
    dni = H.dni_gv(*H.seriya_gv(24, k=k))[0]
    assert H.storona(dni, p(maks), e) == (1.0 if est else None)
    assert H.storona(dni, H.pravila(), e) == 1.0                                         # контроль: без поля сделка есть


@pytest.mark.parametrize("e", [0, 1])
def test_obe_storony_otbirayutsya_odinakovo(e):
    for storona_, ozh in ((-1, 1.0), (1, -1.0)):
        dni = H.dni_gv(*H.seriya_gv(24, k=-0.7), storona=storona_)[0]
        assert H.storona(dni, p(-0.5), e) == ozh
        dni = H.dni_gv(*H.seriya_gv(24, k=0.7), storona=storona_)[0]
        assert H.storona(dni, p(-0.5), e) is None and H.storona(dni, H.pravila(), e) == ozh


@pytest.mark.parametrize("e", [0, 1])
def test_granica_vklyuchena_i_strogo_vyshe_ne_prohodit(e):
    g, v = H.seriya_gv(24, seed=11)
    dni = H.dni_gv(g, v)[0]
    vh, d = ryad(dni)
    r = float(sk.rho(vh, d, 20)[-1])
    assert np.isfinite(r)
    assert H.storona(dni, p(r), e) == 1.0 and H.storona(dni, p(r + 1e-9), e) == 1.0
    assert H.storona(dni, p(r - 1e-9), e) is None


@pytest.mark.parametrize("e", [0, 1])
def test_menshe_okno_par_sdelki_net(e):
    """D = 24: окно 23 — дни 1…23 (g определён), окно 24 — день 0 без g: сделки нет (ρ = −1 при любых 23 парах)."""
    dni = H.dni_gv(*H.seriya_gv(24, k=-0.7))[0]
    vh, d = ryad(dni)
    assert H.storona(dni, p(0.0, 23), e) == 1.0 and H.storona(dni, p(0.0, 24), e) is None
    assert np.isfinite(sk.rho(vh, d, 23)[-1]) and np.isnan(sk.rho(vh, d, 24)[-1])


@pytest.mark.parametrize("e", [0, 1])
def test_nulevaya_dispersiya_dayet_otsutstvie_sdelki(e):
    g, v = H.seriya_gv(24, k=-0.7)
    plos = H.dni_gv([0.0] + [0.002] * 23, v)[0]                                          # g постоянен — ρ не определена
    plosv = H.dni_gv(g, [0.001] * 24)[0]                                                 # v постоянен
    for dni in (plos, plosv):
        vh, d = ryad(dni)
        assert np.isnan(sk.rho(vh, d, 20)[-1])
        assert H.storona(dni, p(1.0), e) is None and H.storona(dni, H.pravila(), e) == 1.0


def test_den_D_v_okno_ne_vhodit():
    """v(D) содержит закрытие D: любое закрытие дня D не меняет ни ρ(D), ни ρ раньше."""
    g, v = H.seriya_gv(24, seed=3)
    rs = []
    for c_d in (None, 50.0, 500.0):
        vh, d = ryad(H.dni_gv(g, v, c_d=c_d)[0])
        rs.append(sk.rho(vh, d, 20))
    assert np.array_equal(rs[0], rs[1], equal_nan=True) and np.array_equal(rs[0], rs[2], equal_nan=True)


def test_maska_pustoj_ryad():
    class R:
        n, t, c, o, v = 0, np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0), np.zeros(0)
    assert len(sk.maska(R, vn.Dni(R), sk.Sklonnost(20, 0.0))) == 0
