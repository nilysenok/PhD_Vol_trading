"""K51: `razryv_otkr.oborot_rang` {okno, luchshie | hudshie} — сделки только у бумаг с рангом среди N наибольших (наименьших) по среднему обороту за `okno` дней до D (день D не входит).
Оборот — как у `otbor.oborot` (поправка K38b: VTBR до консолидации — / 5000), ранг — среди бумаг с определённой мерой, при равенстве — по тикеру, отбор — после `maks_signalov`.
17 бумаг, все с длинным сигналом (z = −3) в день D = 24; объём бара — 1e5·(номер бумаги + 1), у VTBR объём наибольший (1,7e6), но оборот в рублях — наименьший."""
import math

import pytest

import kontr_pr_k51 as T
from moex_volatility.kontr.pravila import oborot, oborot_rang as orn, shirota

VSE = {t: -3.0 for t in T.BUMAGI}
BAZA = {t: 1e5 * (i + 1) for i, t in enumerate(T.BUMAGI)}


def obem_(**izm):
    """Объём бара: BAZA; izm — {тикер: функция (день, бар) → объём}."""
    return lambda t, d, b: izm[t](d, b) if t in izm else BAZA[t]


def sd(obem, okno=5, dni=None, **pole):
    return set(T.sd17(dni or T.dni17(VSE), T.pravila(oborot_rang={"okno": okno, **pole}), obem))


def test_luchshie_n_beret_n_bumag_s_naibolshim_oborotom_vtbr_s_popravkoj():
    assert sd(obem_(), luchshie=3) == {"TATN", "SBER", "RTKM"} == T.top(obem_(), 5, 3)                       # VTBR (1,7e6 штук) — не первая: оборот / 5000
    assert sd(obem_(), luchshie=1) == {"TATN"} and len(sd(obem_(), luchshie=16)) == 16


def test_hudshie_n_beret_n_bumag_s_naimenshim_oborotom():
    assert sd(obem_(), hudshie=3) == {"VTBR", "AFLT", "ALRS"} == T.top(obem_(), 5, 3, naibolshie=False)
    assert sd(obem_(), hudshie=1) == {"VTBR"}


def test_pri_ravenstve_mery_po_tikeru():
    ob = obem_(ALRS=lambda d, b: BAZA["AFLT"], HYDR=lambda d, b: BAZA["AFLT"])                              # AFLT = ALRS = HYDR
    assert sd(ob, hudshie=2) == {"VTBR", "AFLT"} == T.top(ob, 5, 2, naibolshie=False)
    assert sd(ob, hudshie=4) == {"VTBR", "AFLT", "ALRS", "HYDR"}
    ob2 = obem_(TATN=lambda d, b: BAZA["SBER"])                                                              # TATN = SBER: при двух местах раньше SBER (тикер по возрастанию)
    assert sd(ob2, luchshie=1) == {"SBER"}


def test_den_d_i_pozzhe_v_mery_ne_vhodyat():
    ob = obem_(AFLT=lambda d, b: 1e12 if d >= 24 else BAZA["AFLT"])
    assert sd(ob, luchshie=3) == {"TATN", "SBER", "RTKM"} and sd(ob, hudshie=3) == {"VTBR", "AFLT", "ALRS"}


def test_poslednij_den_okna_vhodit_a_predydushchij_net():
    ob = obem_(AFLT=lambda d, b: 1e12 if d == 23 else BAZA["AFLT"])
    assert "AFLT" in sd(ob, luchshie=3) and T.top(ob, 5, 3) >= {"AFLT"}
    ob = obem_(AFLT=lambda d, b: 1e12 if d == 18 else BAZA["AFLT"])
    assert "AFLT" not in sd(ob, luchshie=3) and "AFLT" in sd(ob, okno=6, luchshie=3)                         # окно 5 — дни 19…23; окно 6 — 18…23


def test_bumaga_bez_opredelennoj_mery_ne_uchastvuet_v_range():
    ob = obem_(TATN=lambda d, b: float("nan") if d == 21 else BAZA["TATN"])                                  # объём не определён в окне — нет меры
    assert sd(ob, luchshie=3) == {"SBER", "RTKM", "PHOR"} and "TATN" not in sd(ob, hudshie=16)


def test_rang_sredi_17_a_ne_sredi_bumag_s_signalom():
    dni = T.dni17({t: -3.0 for t in ("AFLT", "SBER", "TATN", "VTBR", "LKOH")})
    assert sd(obem_(), luchshie=3, dni=dni) == {"SBER", "TATN"}                                              # RTKM — третья по обороту, сигнала нет
    assert sd(obem_(), hudshie=3, dni=dni) == {"VTBR", "AFLT"}


def test_otbor_posle_maks_signalov():
    pyat = T.dni17({t: -3.0 for t in ("AFLT", "SBER", "TATN", "VTBR", "LKOH")})
    chetyre = T.dni17({t: -3.0 for t in ("SBER", "TATN", "VTBR", "LKOH")})
    p = lambda: T.pravila(maks_signalov=4, oborot_rang={"okno": 5, "luchshie": 3})
    assert T.sd17(pyat, p(), obem_()) == {} and set(T.sd17(chetyre, p(), obem_())) == {"SBER", "TATN"}      # пять сигналов > 4 — сделок нет, хотя по рангу прошли бы две


def test_oborot_dnya_tem_zhe_raschetom_chto_oborot_py():
    """`oborot_dnej` бара = закрытие без поправки × объём / делитель — то же, что `oborot._mediany` с окном 1 по одному бару."""
    ist = T.istochnik(T.dni17(VSE), obem_())
    for t in ("AFLT", "VTBR"):
        vh = ist.ryad("10m", "osnovnaya", t, False, "osnovnaya")
        sutki, dn = orn.oborot_dnej(vh, t)
        k = oborot.MNOZHITEL.get(t, 1.0)
        assert len(dn) == 25 and math.isclose(dn[24], sum(vh.craw[288:300] * vh.v[288:300]) / k, rel_tol=1e-12)
        assert oborot._mediany(vh, 1, k)[289] == pytest.approx(vh.craw[288] * vh.v[288] / k)               # бар 288 / k — та же формула


def test_mera_dnya_ruchnaya_formula():
    ist = T.istochnik(T.dni17(VSE), obem_())
    sutki, dop = orn.tablica(ist, T.pravila(oborot_rang={"okno": 5, "luchshie": 3}), False, "osnovnaya")
    assert dop[-1].sum() == 3 and dop[-1][shirota.BUMAGI.index("TATN")] and not dop[-1][shirota.BUMAGI.index("VTBR")]
    assert not dop[3].any()                                                                                  # день 3 — окна 5 дней нет ни у одной бумаги
