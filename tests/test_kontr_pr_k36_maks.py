"""K36, поле `razryv_otkr.maks`: известные ответы — S1 (`sila = z`): разрыв 7σ при maks 6 — входа нет, 5σ — есть, граница |z| = maks включена, обе стороны, оба исполнения; S2 (`polosa_razryva`):
G вне M ± maks·S — входа нет. `null` не меняет прежних сделок. Синтетика: история 100, 101, 100, 101, 100, 101 (σ доходностей окна 5 считается руками), день D = 6 плоский по O, день 7 плоский."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k30 as P
from moex_volatility.kontr.pravila import razryv_otkr, variant, vnutridnevnye as vn
from test_kontr_pr_k30_polosa import stsenarij

R = [np.log(b / a) for a, b in zip(K.ISTORIYA[:-1], K.ISTORIYA[1:])]                     # доходности дней 1…5
SIGMA = (sum((x - sum(R) / 5) ** 2 for x in R) / 4) ** 0.5
C = K.ISTORIYA[-1]                                                                           # закрытие дня D−1 = 101


def sdelki_z(z, maks, e=0, napravleniya="obe", sid="S1"):
    """Сделки S1 при разрыве z·σ (O = C·e^{z·σ}): плоский день D по O; `maks` — поле блока."""
    o = C * float(np.exp(z * SIGMA))
    dni = [K.pl(c) for c in K.ISTORIYA] + [K.pl(o), K.pl(o)]
    b = {**K.ro("z", 5, 1.5), "maks": maks}
    a = K.pravila_d("razryv_otkr", b, napravleniya=napravleniya)
    s2 = K.pravila_d("razryv_otkr", K.ro("polosa", 5, 1.5), napravleniya=napravleniya)
    p = variant.iz_slovarya({"id": "m", "S1": a, "S2": s2, "den": "osnovnaya"}).S1
    return K.baru(K.istochnik(dni), p, razryv_otkr)[3][e]["AFLT"][0]


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("z,storona", [(-7.0, 1.0), (7.0, -1.0)])
def test_7_sigma_pri_maks_6_vhoda_net_5_sigma_est(e, z, storona):
    assert len(sdelki_z(z, 6.0, e)) == 0                                  # 7σ > 6
    tr = sdelki_z(z * 5 / 7, 6.0, e)                                      # 5σ ≤ 6
    assert tr[:, 0].tolist() == [72.0 + e] and tr[:, 1].tolist() == [storona]
    assert len(sdelki_z(z, None, e)) == 1                                 # без `maks` 7σ входит


def test_maks_null_ne_menyaet_sdelok_ostalnye_porogi():
    for z in (-1.0, -1.6, -5.0, -12.0, 2.0, 12.0):
        assert sdelki_z(z, None).tolist() == sdelki_z(z, 100.0).tolist()


def test_granica_maks_vklyuchena_signal_nezavisimoj_formuloj():
    """|z| = maks — вход есть; на шаг float внутрь — нет (обе стороны); z считается тем же выражением, что в движке."""
    rng = np.random.default_rng(6)
    zakr = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.015, 60)))
    o = np.r_[zakr[0], zakr[:-1]] * np.exp(rng.normal(0, 0.03, 60))
    dni = [[(a, max(a, c), min(a, c), c)] + K.pl(c, 11) for a, c in zip(o, zakr)]
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    d = vn.Dni(vh)
    z = np.log(o / np.r_[np.nan, zakr[:-1]]) / vn.sigma_dnej(d.cl, 8)
    k = int(np.nanargmax(np.abs(z)))
    for maks, ozh in ((abs(z[k]), True), (float(np.nextafter(abs(z[k]), 0.0)), False)):
        dl, kr = razryv_otkr.signal(vh, d, razryv_otkr.RazryvOtkr("z", 8, 1.0, maks=maks))
        assert (dl | kr)[k] == ozh
    dl0, kr0 = razryv_otkr.signal(vh, d, razryv_otkr.RazryvOtkr("z", 8, 1.0))
    dl, kr = razryv_otkr.signal(vh, d, razryv_otkr.RazryvOtkr("z", 8, 1.0, maks=2.0))
    assert np.array_equal(dl, dl0 & (z >= -2.0)) and np.array_equal(kr, kr0 & (z <= 2.0)) and (dl0 != dl).any()


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("g6,storona,net", [(-0.06, 1.0, True), (-0.04, 1.0, False), (0.08, -1.0, True), (0.06, -1.0, False)])
def test_polosa_razryva_vne_maks_s(e, g6, storona, net):
    """M = 0,01, S = 0,01, k = 2, maks = 6: G = M − 7S = −0,06 и M + 7S = 0,08 — вне полосы maks, входа нет; M − 5S = −0,04 и M + 5S = 0,06 — вход есть."""
    dni, _, _ = stsenarij(g6, 100.0)
    tr = P.sdelki(dni, P.blok(maks=6.0), e=e)[2]
    assert (len(tr) == 0) == net
    if not net:
        assert tr[:, 1].tolist() == [storona]
    assert len(P.sdelki(dni, P.blok(), e=e)[2]) == 1                       # без maks все четыре — входы
