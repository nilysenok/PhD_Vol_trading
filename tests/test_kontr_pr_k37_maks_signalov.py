"""K37, поле `razryv_otkr.maks_signalov`: известные ответы на 17 рядах — 4 сигнала дня при m = 3: сделок нет ни по одной бумаге; 3 сигнала при m = 3: сделки у всех трёх; результат не зависит от порядка бумаг;
сигналом считается любая сторона; `null` не меняет прежних сделок. День D = 6 (бар 72), исполнения «закрытие t» (вход по открытию, бар 72) и «следующий бар» (бар 73)."""
import pytest

import kontr_pr_k37 as H
from moex_volatility.kontr.pravila import razryv_otkr

LONG, SHORT = -5.0, 5.0                  # разрыв 5σ вниз (длинная) и вверх (короткая): |z| = 5 > порога 1,5


def sd(sig, m, tikery=H.BUMAGI, bumagi=H.BUMAGI, **kw):
    """Сделки S1: источник с рядами `tikery` (порядок важен), в расчёте бумаги `bumagi`, `maks_signalov` = m (None — поля нет)."""
    ist, n = H.istochnik17(sig, tikery=tikery)
    p = H.variant37({"maks_signalov": m} if m is not None else {}, **kw).S1
    return H.sdelki17(ist, p, tuple(bumagi), n=n)


def test_4_signala_pri_m_3_sdelok_net_3_signala_est_u_vseh_trekh():
    chetyre = {"AFLT": LONG, "ALRS": SHORT, "HYDR": LONG, "IRAO": SHORT}
    for e in (0, 1):
        assert H.torgovali(sd(chetyre, 3), e) == []                                          # 4 > 3 — день пустой у всех, в том числе у бумаг с сигналом
        assert H.torgovali(sd(chetyre, 4), e) == ["AFLT", "ALRS", "HYDR", "IRAO"]            # 4 ≤ 4
        assert H.torgovali(sd(chetyre, None), e) == ["AFLT", "ALRS", "HYDR", "IRAO"]
    tri = dict(list(chetyre.items())[:3])
    x = sd(tri, 3)
    for e in (0, 1):
        assert H.torgovali(x, e) == ["AFLT", "ALRS", "HYDR"]
        assert [x[e][t][0, 0] for t in ("AFLT", "ALRS", "HYDR")] == [float(H.BAR_D + e)] * 3
        assert [x[e][t][0, 1] for t in ("AFLT", "ALRS", "HYDR")] == [1.0, -1.0, 1.0]           # стороны: длинная, короткая, длинная


def test_m_1_i_2_signala_granica_vklyuchena():
    dva = {"LKOH": LONG, "SBER": SHORT}
    assert H.torgovali(sd(dva, 1)) == [] and H.torgovali(sd(dva, 2)) == ["LKOH", "SBER"]
    odin = {"SBER": SHORT}
    assert H.torgovali(sd(odin, 1)) == ["SBER"]


def test_rezultat_ne_zavisit_ot_poryadka_bumag():
    sig = {"AFLT": LONG, "MTSS": SHORT, "VTBR": LONG, "SBER": LONG}
    pryamoj = sd(sig, 4)
    obratnyj = sd(sig, 4, tikery=tuple(reversed(H.BUMAGI)), bumagi=tuple(reversed(H.BUMAGI)))
    for e in (0, 1):
        assert H.torgovali(pryamoj, e) == H.torgovali(obratnyj, e) == ["AFLT", "MTSS", "SBER", "VTBR"]
        for t in H.BUMAGI:
            assert pryamoj[e][t].tolist() == obratnyj[e][t].tolist()
    assert H.torgovali(sd(sig, 3)) == [] and H.torgovali(sd(sig, 3, tikery=tuple(reversed(H.BUMAGI)))) == []


def test_chislo_signalov_po_vsem_17_dazhe_pri_podmnozhestve_bumag_v_schete():
    """Счёт общий по всем 17 бумагам источника: при расчёте только двух бумаг сигналы остальных 15 тоже считаются."""
    sig = {"AFLT": LONG, "ALRS": SHORT, "HYDR": LONG, "IRAO": SHORT}
    ist, n = H.istochnik17(sig)
    p = H.variant37({"maks_signalov": 3}).S1
    assert H.torgovali(H.sdelki17(ist, p, ("AFLT", "ALRS"), n=n)) == []                  # 4 сигнала из 17 > 3, хотя в расчёте две бумаги
    p = H.variant37({"maks_signalov": 4}).S1
    assert H.torgovali(H.sdelki17(ist, p, ("AFLT", "ALRS"), n=n)) == ["AFLT", "ALRS"]
    chisla = razryv_otkr.chislo_signalov(ist, p, False, "osnovnaya", None)
    assert chisla == {int(ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya").t[H.BAR_D] // 86400 // 10 ** 9): 4}


def test_dlinnye_korotkie_ne_schitayutsya():
    """Набор правил «только длинные»: короткие сигналы не входят в счёт — 2 длинных + 2 коротких при m = 2 торгуют двое длинных."""
    sig = {"AFLT": LONG, "ALRS": SHORT, "HYDR": LONG, "IRAO": SHORT}
    ist, n = H.istochnik17(sig)
    p = H.variant37({"maks_signalov": 2}, napravleniya="dlinnye").S1
    assert H.torgovali(H.sdelki17(ist, p, n=n)) == ["AFLT", "HYDR"]


def test_null_ne_menyaet_sdelok_bez_signalov_net_sdelok():
    sig = {"AFLT": LONG, "ALRS": SHORT}
    assert sd(sig, None)[0]["AFLT"].tolist() == sd(sig, 17)[0]["AFLT"].tolist()
    assert H.torgovali(sd({}, 1)) == []


def test_bez_chisla_oshibka():
    ist, n = H.istochnik17({"AFLT": LONG})
    p = H.variant37({"maks_signalov": 1}).S1
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    from moex_volatility.kontr.pravila import vnutridnevnye as vn
    with pytest.raises(ValueError, match="maks_signalov"):
        razryv_otkr.sdelki(vh, vn.Dni(vh), (None, None), p, 0, 0)
