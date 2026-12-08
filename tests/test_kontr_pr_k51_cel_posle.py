"""K51: `razryv_otkr.cel_posle` {vremya, cel} — до бара с началом `vremya` уровень цели прежний, с него (включительно) — новый, ближе к цене входа; бар смены открылся не хуже нового уровня — выход по открытию.
Известные ответы на день D = 6 (бары 72…83; бар i — 09:50 + 10·i минут, бар 6 дня — 10:50): покупка по VN (U = 98,5…, U′ при 0,25 — 97,3…), продажа по VV (U = 103,6…, U′ — 104,9…)."""
import pytest

import kontr_pr_k50 as T50
from moex_volatility.kontr.pravila import cel_posle

VN, VV, U_DL, U_KR = T50.VN, T50.T.VVERH, T50.UD, T50.T.U_KR
C_NOV = 0.25
UN_DL, UN_KR = VN + C_NOV * (101.0 - VN), VV + C_NOV * (101.0 - VV)
CP = {"vremya": "10:50", "cel": C_NOV}


def p_(**kw):
    return T50.T.pravila(cel_posle=kw.get("cel_posle", CP), **{k: v for k, v in kw.items() if k != "cel_posle"})


def pokupka(**bary):
    return T50.dd_(T50.den(VN, **bary))


def prodazha(**bary):
    return T50.dd_(T50.den(VV, **bary))


def tr(dd, e, cp=CP):
    return T50.tr(dd, p_(cel_posle=cp), e)


def b(o=None, h=None, l=None, c=None, bazovyj=VN):
    """Бар (open, high, low, close) от плоского уровня bazovyj."""
    return tuple(bazovyj if x is None else x for x in (o, h, l, c))


@pytest.mark.parametrize("e", [0, 1])
def test_bar_smeny_otkryt_za_novym_urovnem_vyhod_po_otkrytiyu(e):
    assert tr(pokupka(b6=b(o=97.5, h=97.6)), e) == [T50.rt(72 + e, VN, 78, 97.5, 1)]                      # 97,5 ≥ U′ = 97,3…: выход по открытию 97,5, не по U′
    assert tr(prodazha(b6=b(o=104.5, l=104.4, bazovyj=VV)), e) == [T50.rt(72 + e, VV, 78, 104.5, -1)]


@pytest.mark.parametrize("e", [0, 1])
def test_do_vremeni_uroven_prezhnij_s_bara_vremeni_novyj(e):
    dl = pokupka(b5=b(h=97.5), b6=b(h=97.4))                                                              # бар 5 (10:40): high выше U′, но ниже U — выхода нет; бар 6: high выше U′ — выход по U′
    kr = prodazha(b5=b(l=104.0, bazovyj=VV), b6=b(l=104.8, bazovyj=VV))
    assert tr(dl, e) == [T50.rt(72 + e, VN, 78, UN_DL, 1)] and tr(kr, e) == [T50.rt(72 + e, VV, 78, UN_KR, -1)]


@pytest.mark.parametrize("e", [0, 1])
def test_do_vremeni_vyhod_po_staroj_celi(e):
    assert tr(pokupka(b2=b(h=99.0)), e) == [T50.rt(72 + e, VN, 74, U_DL, 1)]                              # бар 2 (10:10) — до смены: выход по U
    assert tr(prodazha(b2=b(l=103.0, bazovyj=VV)), e) == [T50.rt(72 + e, VV, 74, U_KR, -1)]


@pytest.mark.parametrize("e", [0, 1])
def test_pozdnee_poslednego_bara_dnya_uroven_ne_menyaetsya(e):
    d = pokupka(b5=b(h=97.5))
    assert tr(d, e, {"vremya": "15:00", "cel": C_NOV}) == T50.tr(d, T50.T.pravila(), e) == [T50.rt(72 + e, VN, 83, VN, 1)]


@pytest.mark.parametrize("e", [0, 1])
def test_bez_dostizheniya_novoj_celi_vyhod_po_zakrytiyu_dnya(e):
    assert tr(pokupka(b5=b(h=97.5)), e) == [T50.rt(72 + e, VN, 83, VN, 1)]


def test_vhod_posle_bara_smeny_dejstvuet_tolko_novyj_uroven():
    """Сделка входит на баре 73 (e = 1), смена на баре 72 (09:50 — бар 0): вся сделка под новым уровнем."""
    d = pokupka(b1=b(h=97.5))
    assert tr(d, 1, {"vremya": "09:50", "cel": C_NOV}) == [T50.rt(73, VN, 73, UN_DL, 1)]
    assert T50.tr(d, T50.T.pravila(), 1) == [T50.rt(73, VN, 83, VN, 1)]


def test_bar_smeny_pervyj_bar_ne_ranshe_vremeni():
    """Бар смены — первый бар дня с началом не раньше `vremya` (при дыре в данных — следующий); после последнего бара дня — None."""
    from moex_volatility.kontr.pravila import vnutridnevnye as vn
    vh = T50.T.ist(pokupka()).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    d = vn.Dni(vh)
    assert cel_posle.bar_smeny(d, 6, "10:50") == 78 and cel_posle.bar_smeny(d, 6, "11:40") == 83 and cel_posle.bar_smeny(d, 6, "11:50") is None
    assert cel_posle.bar_smeny(d, 6, "09:50") == 72
