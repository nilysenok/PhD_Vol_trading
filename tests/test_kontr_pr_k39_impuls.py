"""K39, поле `impuls.maks_signalov`: известные ответы на 17 рядах — 4 сигнала дня при m = 3: сделок нет ни по одной бумаге; 3 сигнала при m = 3: сделки у всех трёх; порядок бумаг не влияет;
сигналом считается любая сторона (короткая — если направления набора её допускают); `null` не меняет прежних сделок. День D = 5, «закрытие t» — вход на баре 66, «следующий бар» — на 67."""
import pytest

import kontr_pr_k39 as T
from moex_volatility.kontr.pravila import impuls
from moex_volatility.kontr.pravila import vnutridnevnye as vn

CHETYRE = {"AFLT": T.LONG, "ALRS": T.SHORT, "HYDR": T.LONG, "IRAO": T.SHORT}


def sd(sig, m, tikery=T.BUMAGI, bumagi=T.BUMAGI, **kw):
    ist, n = T.istochnik_i(sig, tikery=tikery)
    return T.sdelki_i(ist, T.variant_i(m, **kw), n, bumagi)


def test_4_signala_pri_m_3_sdelok_net_3_signala_est_u_vseh_trekh():
    for e in (0, 1):
        assert T.torgovali(sd(CHETYRE, 3), e) == []                                            # 4 > 3 — день пустой у всех, в том числе у бумаг с сигналом
        assert T.torgovali(sd(CHETYRE, 4), e) == ["AFLT", "ALRS", "HYDR", "IRAO"]              # 4 ≤ 4
        assert T.torgovali(sd(CHETYRE, None), e) == ["AFLT", "ALRS", "HYDR", "IRAO"]
    x = sd(dict(list(CHETYRE.items())[:3]), 3)
    for e in (0, 1):
        assert T.torgovali(x, e) == ["AFLT", "ALRS", "HYDR"]
        assert [x[e][t][0, 0] for t in ("AFLT", "ALRS", "HYDR")] == [float(66 + e)] * 3
        assert [x[e][t][0, 1] for t in ("AFLT", "ALRS", "HYDR")] == [1.0, -1.0, 1.0]


def test_m_1_i_2_signala_granica_vklyuchena():
    dva = {"LKOH": T.LONG, "SBER": T.SHORT}
    assert T.torgovali(sd(dva, 1)) == [] and T.torgovali(sd(dva, 2)) == ["LKOH", "SBER"]
    assert T.torgovali(sd({"SBER": T.SHORT}, 1)) == ["SBER"]


def test_rezultat_ne_zavisit_ot_poryadka_bumag():
    sig = {"AFLT": T.LONG, "MTSS": T.SHORT, "VTBR": T.LONG, "SBER": T.LONG}
    obr = tuple(reversed(T.BUMAGI))
    pryamoj, obratnyj = sd(sig, 4), sd(sig, 4, tikery=obr, bumagi=obr)
    for e in (0, 1):
        assert T.torgovali(pryamoj, e) == T.torgovali(obratnyj, e) == ["AFLT", "MTSS", "SBER", "VTBR"]
        for t in T.BUMAGI:
            assert pryamoj[e][t].tolist() == obratnyj[e][t].tolist()
    assert T.torgovali(sd(sig, 3)) == [] and T.torgovali(sd(sig, 3, tikery=obr)) == []


def test_chislo_signalov_po_vsem_17_dazhe_pri_podmnozhestve_bumag_v_schete():
    ist, n = T.istochnik_i(CHETYRE)
    assert T.torgovali(T.sdelki_i(ist, T.variant_i(3), n, ("AFLT", "ALRS"))) == []          # 4 сигнала из 17 > 3, хотя в расчёте две бумаги
    p = T.variant_i(4)
    assert T.torgovali(T.sdelki_i(ist, p, n, ("AFLT", "ALRS"))) == ["AFLT", "ALRS"]
    t0 = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya").t[5 * 12]
    assert impuls.chislo_signalov(ist, p, False, "osnovnaya") == {int(t0 // vn.SUTKI): 4}


def test_dlinnye_korotkie_ne_schitayutsya():
    """«Только длинные»: короткие сигналы не входят в счёт — 2 длинных + 2 коротких при m = 2 торгуют двое длинных."""
    ist, n = T.istochnik_i(CHETYRE)
    assert T.torgovali(T.sdelki_i(ist, T.variant_i(2, napravleniya="dlinnye"), n)) == ["AFLT", "HYDR"]


def test_null_ne_menyaet_sdelok_bez_signalov_net_sdelok():
    sig = {"AFLT": T.LONG, "ALRS": T.SHORT}
    assert sd(sig, None)[0]["AFLT"].tolist() == sd(sig, 17)[0]["AFLT"].tolist()
    assert T.torgovali(sd({}, 1)) == []


def test_bez_chisla_oshibka():
    ist, n = T.istochnik_i({"AFLT": T.LONG})
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    with pytest.raises(ValueError, match="maks_signalov"):
        impuls.sdelki(vh, vn.Dni(vh), (None, None), T.variant_i(1), 0, 0)


@pytest.mark.parametrize("m", [0, -1])
def test_oshibka_zagruzki_maks_signalov_men_she_1(m):
    with pytest.raises(Exception, match="maks_signalov"):
        T.variant_i(m)
