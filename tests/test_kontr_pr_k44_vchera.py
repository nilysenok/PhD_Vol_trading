"""K44, `razryv_otkr.vchera` и `vchera_sigma`: известные ответы. История `ISTORIYA` (закрытия 100, 101, 100, 101, 100, 101): r(D−1) = +1 %; `DL` — разрыв вниз (знаки разные: «protiv»), `KR` — вверх («po»).
`vchera_sigma`: 22 закрытия дней 0…21 (`zakr_22`: 100 / 101 попеременно, день 21 — x), день D = 22; σ — ddof = 1 по r(1) … r(20) (вчерашняя r(21) не входит), сверка с `statistics.stdev`."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k42 as T42
import kontr_pr_k44 as T
from moex_volatility.kontr.pravila import razryv_otkr, vchera, vnutridnevnye as vn


def sdelki(den, **kw):
    return T.sdelki(T.ist_iz(T.df_ob(T42.dni(den))), T.pravila(**kw), 0)


@pytest.mark.parametrize("vch,dl,kr", [("po", False, True), ("protiv", True, False), (None, True, True)])
def test_po_i_protiv_znak_vcherashnej_dohodnosti_k_znaku_razryva(vch, dl, kr):
    assert bool(sdelki(T.DL, vchera=vch)) is dl                  # DL: g < 0, r(D−1) = +1 % — знаки разные
    assert bool(sdelki(T.KR, vchera=vch)) is kr                  # KR: g > 0, r(D−1) = +1 % — знаки одинаковые


def test_vchera_otricatelnaya_dohodnost():
    """r(D−1) < 0 (закрытия …, 101, 100): DL (g < 0) — «po», KR (g > 0) — «protiv»."""
    zakr = (100.0, 101.0, 100.0, 101.0, 101.0, 100.0)
    for bary, po in ((T.DL, True), (T.KR, False)):
        ist = T.ist_iz(T.df_ob(T.dni_zakr(zakr, bary)))
        for vch, ozhid in (("po", po), ("protiv", not po)):
            assert bool(T.sdelki(ist, T.pravila(vchera=vch))) is ozhid, (bary[0], vch)


@pytest.mark.parametrize("vch", ["po", "protiv"])
def test_nulevaya_vcherashnyaya_dohodnost_sdelok_ne_dayot(vch):
    zakr = (100.0, 101.0, 100.0, 101.0, 101.0, 101.0)
    for bary in (T.DL, T.KR):
        ist = T.ist_iz(T.df_ob(T.dni_zakr(zakr, bary)))
        assert T.sdelki(ist, T.pravila(vchera=vch)) == []
        assert T.sdelki(ist, T.pravila()) != []                  # контроль: без поля сделка есть


def test_maska_vchera_po_dnyam_ruchnoj():
    """По всем дням: знак r(k−1) · g(k) — независимый расчёт по закрытиям и открытиям (дни плоские, день 6 — открытие 97)."""
    zakr = [100.0, 102.0, 101.0, 101.0, 103.0, 99.0]
    otkr = zakr + [97.0]
    dni = T.dni_zakr(zakr, K.pl(97.0))
    po, pr = T.maska_vchera(dni, "po"), T.maska_vchera(dni, "protiv")
    for k in range(7):
        if k < 2:
            assert not po[k] and not pr[k]
            continue
        r, g = zakr[k - 1] / zakr[k - 2] - 1.0, otkr[k] / zakr[k - 1] - 1.0
        assert po[k] == (r * g > 0) and pr[k] == (r * g < 0), k


@pytest.mark.parametrize("x", [101.0, 103.0, 97.0])
def test_sigma_ruchnoj_i_granica(x):
    """|r(21)| / σ = k: `maks` чуть выше k — допуск, чуть ниже — отказ; `min` наоборот."""
    zakr = T.zakr_22(x)
    k = abs(zakr[21] / zakr[20] - 1.0) / T.ruchnoj_sigma(zakr, 22)
    dni = T.dni_zakr(zakr, K.pl(95.0))
    for kk, flag, ozhid in ((k * 1.0001, "maks", True), (k * 0.9999, "maks", False), (k * 1.0001, "min", False), (k * 0.9999, "min", True)):
        assert bool(T.maska_vchera(dni, None, {flag: kk})[22]) is ozhid, (x, kk, flag)


def test_sigma_vcherashnij_den_ne_vhodit_v_okno():
    zakr = T.zakr_22(103.0)
    vh = K.istochnik(T.dni_zakr(zakr, K.pl(95.0))).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    s = vchera.sigma(vn.Dni(vh))
    assert s[22] == pytest.approx(T.ruchnoj_sigma(zakr, 22))
    assert abs(T.ruchnoj_sigma(zakr, 23) - s[22]) > 1e-4         # окно, сдвинутое на вчерашний день, — другое число
    assert all(x != x for x in s[:22])                           # окна нет (нужны r(D−21) … r(D−2), то есть D ≥ 22)


def test_sigma_nulevoj_razmah_ili_net_okna_sdelok_net():
    ploskie = [100.0] * 22
    assert not T.maska_vchera(T.dni_zakr(ploskie, K.pl(95.0)), None, {"min": 0.0001}).any()
    assert not T.maska_vchera(T.dni_zakr(ploskie, K.pl(95.0)), None, {"maks": 5.0}).any()
    assert not T.maska_vchera(T.dni_zakr(T.zakr_22(103.0)[:21], K.pl(95.0)), None, {"maks": 5.0}).any()


def test_usloviya_vmeste_i_s_obyomom():
    """Условия вместе — «и»: DL (V = 60, ρ = 2): `protiv` — сделка; вместе с объёмом `maks` 1,5 — нет; `po` — нет."""
    ist = T.ist_ob(T.DL, 60.0)
    assert T.sdelki(ist, T.pravila(vchera="protiv")) != []
    assert T.sdelki(ist, T.pravila(vchera="protiv", obem={"okno": 5, "maks": 1.5})) == []
    assert T.sdelki(ist, T.pravila(vchera="po")) == []


def test_s_polosa_doh():
    """S2 `polosa_doh` (дни `ZAKR`, r(D−1) = +10 %, разрыв вниз): `protiv` — сделка, `po` — нет."""
    ist = T.ist_iz(T.df_ob(T.dni_zakr(T42.ZAKR, K.pl(98.0))))
    assert len(T.sdelki(ist, T42.s2(T42.blok(vchera="protiv")), 0)) == 1
    assert T.sdelki(ist, T42.s2(T42.blok(vchera="po")), 0) == []


def test_maks_signalov_schitaet_do_vcherashnego_otbora():
    """AFLT (r(D−1) = +1 %) и ALRS (r(D−1) < 0), у обеих сигнал и разрыв вниз; `protiv`: допуск у AFLT. `maks_signalov` 1 — сигналов 2 > 1, сделок нет; 2 — у AFLT сделка, у ALRS нет."""
    ist = T.ist_iz(T.df_ob(T42.dni(T.DL)), T.df_ob(T.dni_zakr((100.0, 101.0, 100.0, 101.0, 102.0, 101.0), T.DL)))
    for m, n_aflt in ((1, 0), (2, 1)):
        p = T.pravila(vchera="protiv", maks_signalov=m)
        ch = razryv_otkr.chislo_signalov(ist, p, False, "osnovnaya", None)
        assert sorted(ch.values()) == [2]
        assert (len(T.sdelki(ist, p, 0, ch, "AFLT")), len(T.sdelki(ist, p, 0, ch, "ALRS"))) == (n_aflt, 0)
