"""K37, поле `razryv_otkr.otnositelno_indeksa`: известные ответы — разрыв бумаги 3 %, индекса 3 % — сигнала нет; индекса 0 % — есть; противоположные знаки g и g^отн — нет; σ — по относительным
доходностям; S1 (`z`) и S2 (`polosa_razryva`); нет дня индекса или совпадения начала первого бара — сигнала нет; `null` — прежнее поведение. День D = 6 (бар 72), история — `kontr_pr_k37`."""
import math

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k30 as P
import kontr_pr_k37 as H
from moex_volatility.kontr.pravila import razryv_indeks, razryv_otkr, vnutridnevnye as vn

OTN = {"otnositelno_indeksa": True}


def sd(g, gi, blok=OTN, e=0, ind=None):
    """Сделки S1 бумаги AFLT: разрыв бумаги g (ln; z = g / σ), разрыв индекса gi (ln) либо готовый индекс `ind`; блок `razryv_otkr`."""
    ist, n = H.istochnik17({"AFLT": g / H.SIGMA}, ind=H.indeks_gi(gi) if ind is None else ind, tikery=("AFLT",))
    p = H.variant37(blok).S1
    return H.sdelki17(ist, p, ("AFLT",), n=n)[e]["AFLT"]


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("znak", [-1.0, 1.0])
def test_razryv_3_i_3_signala_net_indeksa_0_signal_est(e, znak):
    g = 0.03 * znak
    assert len(sd(g, g, e=e)) == 0                                                            # g^отн = 0
    tr = sd(g, 0.0, e=e)                                                                      # g^отн = g: z = ±2,8 > 1,5
    assert tr[:, 0].tolist() == [float(H.BAR_D + e)] and tr[:, 1].tolist() == [-znak]       # разрыв вниз — длинная
    assert len(sd(g, 0.0, blok={}, e=e)) == 1                                                  # без поля — тот же сигнал по цене бумаги
    assert len(sd(g, g, blok={}, e=e)) == 1                                                    # без поля индекс не учитывается (разрыв 3 % > порога бумаги)


@pytest.mark.parametrize("g,gi", [(0.01, 0.05), (-0.01, -0.05)])
def test_protivopolozhnye_znaki_signala_net(g, gi):
    """g = +1 %, g^инд = +5 %: g^отн = −4 % (z = −3,7 — длинная по g^отн), но разрыв бумаги вверх — бумага открылась в сторону, обратную относительному разрыву: сигнала нет. Зеркально."""
    assert len(sd(g, gi)) == 0


def test_znak_soglasovan_kontrol_znachimosti():
    """Тот же |g^отн| = 4 %, но знак g согласован с g^отн: сигнал есть (контроль: правило знака не отключает сигнал целиком)."""
    tr = sd(-0.01, 0.03)                                                                      # g = −1 %, g^инд = +3 %: g^отн = −4 %, оба вниз — длинная
    assert tr[:, 1].tolist() == [1.0]
    assert sd(0.01, -0.03)[:, 1].tolist() == [-1.0]                                           # зеркально — короткая


def test_sigma_po_otnositelnym_dohodnostyam():
    """Индекс колеблется в истории: σ относительных доходностей другая, z^отн считается по ней. Независимая формула."""
    ind_c = [1000.0, 1030.0, 1000.0, 1030.0, 1000.0, 1030.0]
    g, gi = -0.05, 0.0
    c = list(K.ISTORIYA)
    rel = [math.log(c[d] / c[d - 1]) - math.log(ind_c[d] / ind_c[d - 1]) for d in range(1, 6)]
    m = sum(rel) / 5
    s = (sum((x - m) ** 2 for x in rel) / 4) ** 0.5
    ginst = math.log(1030.0 / 1030.0 * 1.0)                                                    # индекс дня D — в закрытии 1030 (gi = 0)
    o = H.C0 * math.exp(g)
    z_otn = (g - ginst) / s
    z_cena = g / H.SIGMA
    assert abs(z_otn) > 1.5 and abs(z_otn - z_cena) > 0.5
    dni = [K.pl(x) for x in K.ISTORIYA] + [K.pl(o)] * 2
    idf = K.indeks_df(8, close=ind_c + [1030.0, 1030.0])
    vh = K.istochnik(dni, ind=idf).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    ind = K.istochnik(dni, ind=idf).indeks("10m", "osnovnaya", "osnovnaya")
    gi_, rd = razryv_indeks.otnositelnye(vh, vn.Dni(vh), ind)
    assert gi_[6] == pytest.approx(ginst, abs=1e-15) and rd[1:6].tolist() == pytest.approx(rel, abs=1e-15)
    assert razryv_indeks.sigma_ryada(rd, 5)[6] == pytest.approx(s, abs=1e-15)
    dl, kr = razryv_otkr.signal(vh, vn.Dni(vh), razryv_otkr.RazryvOtkr("z", 5, 1.5, otnositelno_indeksa=True), ind)
    assert dl[6] and not kr[6]


def test_polosa_razryva_indeks_vychitaetsya():
    """S2: разрыв дня D = −6 % (M = 1 %, S = 1 % — вход при k = 2), индекс в день D тоже −6 %: g^отн = 0 — сигнала нет; индекс 0 % — вход есть."""
    dni, _, _ = P.dni_po_razryvam((0.0, 0.02, 0.0, 0.02, 0.0, 0.01, -0.06, 0.0))
    n = len(dni)
    for gi, est in ((-0.06, 0), (0.0, 1)):
        c = [1000.0] * 6 + [1000.0 * math.exp(gi)] * (n - 6)
        _, _, tr = P.sdelki(dni, P.blok(otnositelno_indeksa=True), ind=K.indeks_df(n, close=c))
        assert len(tr) == est
    _, _, tr = P.sdelki(dni, P.blok(), ind=K.indeks_df(n, close=[1000.0] * 6 + [940.0] * (n - 6)))
    assert len(tr) == 1                                                                         # без поля индекс не учитывается


def test_net_dnya_indeksa_ili_pervogo_bara_signala_net():
    for portit in (lambda i: H.bez_dnya_indeksa(i, 6), lambda i: H.bez_pervogo_bara(i, 6), lambda i: H.bez_dnya_indeksa(i, 5)):
        assert len(sd(-0.03, 0.0, ind=portit(H.indeks_gi(0.0)))) == 0                           # нет дня D, нет совпадения начала первого бара, нет дня D−1
    assert len(sd(-0.03, 0.0, ind=H.indeks_gi(0.0))) == 1                                       # контроль: целый индекс — сигнал есть


def test_null_otnositelno_ne_menyaet_signala():
    ist, n = H.istochnik17({"AFLT": -3.0}, tikery=("AFLT",))
    a = H.sdelki17(ist, H.variant37({}).S1, ("AFLT",), n=n)
    b = H.sdelki17(ist, H.variant37({"otnositelno_indeksa": None}).S1, ("AFLT",), n=n)
    assert a[0]["AFLT"].tolist() == b[0]["AFLT"].tolist() and len(a[0]["AFLT"]) == 1


def test_bez_ryada_indeksa_oshibka():
    ist, n = H.istochnik17({"AFLT": -3.0}, tikery=("AFLT",))
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    with pytest.raises(ValueError, match="индекса"):
        razryv_otkr.signal(vh, vn.Dni(vh), razryv_otkr.RazryvOtkr("z", 5, 1.5, otnositelno_indeksa=True))
    assert np.isnan(razryv_indeks.otnositelnye(vh, vn.Dni(vh), None)[0]).all()
