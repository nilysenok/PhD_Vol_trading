"""K27, G5: доход позиции — обычный доход баров движка; при `dividendy = true` — с поправкой K16 (позиция, стоявшая на начало бара отсечки, получает ln(1 + x); вход после отсечки
дивиденда этой выплаты не получает), при `false` — без неё; событие и уровни те же. Известные ответы руками (дневной net = gross − комиссия, функцией `pokazateli.dnevnoj`).
Мутант «дивиденд начисляется позиции, открытой в день отсечки» ловится."""
import math

import numpy as np
import pytest

import kontr_pr_k27 as K
from moex_volatility.kontr.pravila import pokazateli, signaly

L = math.log
C = K.COMM
N = len(K.A)
SOB = K.vyplaty((4, 2.0))
X2 = 1.0 / 99.0                          # вторая выплата: D2 = 1, P0 = закрытие бара 6 = 99
# Е: high бара 7 (день второй отсечки) = 100,1 >= U = 100 — выход по уровню на самом баре отсечки
E = K.SC[:7] + [(98.1, 100.1, 97.8, 98.4)] + [(98.4, 98.9, 98.0, 98.5)] * 4


def zapusk(bary, sob, div, modul=None, **kw):
    ist = K.istochnik(bary, sob)
    return ist, K.baru(ist, K.pravila(razryv=K.rd(**kw)), len(bary), div=div, modul=modul)


@pytest.mark.parametrize("div", [False, True])
def test_vhod_posle_otsechki_dividenda_ne_poluchaet(div):
    """А: позиция открыта на закрытии бара отсечки (e = 0) либо на следующем открытии (e = 1) — дневной net по барам: −комиссия, ln(99/98), ln(100/99) − комиссия — при обоих определениях."""
    ist, (pos, gro, kom, sd) = zapusk(K.A, SOB, div)
    raw = ist.ryad("1d", "osnovnaya", "AFLT", False, "fajl")
    net0 = pokazateli.dnevnoj(raw.t, pos[0]["AFLT"], gro[0]["AFLT"], kom[0]["AFLT"], 0, N)["net"]
    net1 = pokazateli.dnevnoj(raw.t, pos[1]["AFLT"], gro[1]["AFLT"], kom[1]["AFLT"], 0, N)["net"]
    assert np.allclose(net0, [0] * 5 + [-C, L(99 / 98), L(100 / 99) - C] + [0] * 4, atol=1e-15)
    assert np.allclose(net1, [0] * 6 + [L(99 / 98.5) - C, L(100 / 99) - C] + [0] * 4, atol=1e-15)
    assert gro[0]["AFLT"][5] == 0.0 and gro[1]["AFLT"][5] == 0.0 and gro[1]["AFLT"][6] == pytest.approx(L(99 / 98.5), abs=1e-15)


@pytest.mark.parametrize("e,vh,ozh_bez", [(0, 5, L(100 / 98)), (1, 6, L(100 / 98.5))])
def test_novaya_otsechka_vo_vremya_pozicii_pri_dividendah_dobavlyaet_ln_1_plus_x(e, vh, ozh_bez):
    """Сценарий С: вторая отсечка на баре 7 при позиции. div = true: сумма gross = ln(цена выхода / цена входа) + ln(1 + 1/99); div = false: без добавки; позиция не меняется."""
    for div, dop in ((False, 0.0), (True, L(1 + X2))):
        ist, (pos, gro, kom, sd) = zapusk(K.SC, K.SOB_C, div, min_dolya=0.01)
        assert gro[e]["AFLT"].sum() == pytest.approx(ozh_bez + dop, abs=1e-13)
        assert gro[e]["AFLT"][7] == pytest.approx(L(98.4 / 99) + dop, abs=1e-13)
        assert sd[e]["AFLT"][0][0, 2] == pytest.approx(ozh_bez + dop, abs=1e-13) and sd[e]["AFLT"][0][0, 0] == vh


@pytest.mark.parametrize("e", [0, 1])
def test_vyhod_po_urovnyu_na_bare_otsechki_sohranyaet_dividend(e):
    """Е: позиция, стоявшая на начало бара второй отсечки (7) и вышедшая на нём по уровню 100, дивиденд получает; он входит и в сделку. e = 0: ln(99/98) + ln(100/99) на барах 6, 7 + ln(1 + x)
    — всего ln(100/98) + ln(1 + x); e = 1: ln(100/98,5) + ln(1 + x)."""
    ist, (pos, gro, kom, sd) = zapusk(E, K.SOB_C, True, min_dolya=0.015)       # x2 = 0,0101 < 0,015 — новой покупки по второй выплате нет
    ozh = (L(100 / 98) if e == 0 else L(100 / 98.5)) + L(1 + X2)
    assert gro[e]["AFLT"].sum() == pytest.approx(ozh, abs=1e-13)
    assert sd[e]["AFLT"][0][0, 2] == pytest.approx(ozh, abs=1e-13) and pos[e]["AFLT"][7] == 0.0
    assert gro[e]["AFLT"][7] == pytest.approx(L(100 / 99) + L(1 + X2), abs=1e-13)


def test_vyhod_po_urovnyu_na_bare_resheniya_ne_meshaet_novomu_vhodu():
    """Е при min_dolya = 0,01: вторая выплата проходит условия, позиция по первой вышла по уровню внутри бара 7 — на закрытии бара 7 бумага не в позиции, вход разрешён (две сделки на баре 7,
    комиссия на выход и на вход). e = 1: вход отложен на открытие бара 8."""
    ist, (pos, gro, kom, sd) = zapusk(E, K.SOB_C, False, min_dolya=0.01)
    assert sd[0]["AFLT"][0][:, 0].tolist() == [5, 7] and kom[0]["AFLT"][7] == 2 * C and pos[0]["AFLT"][7] == 1.0
    assert sd[1]["AFLT"][0][:, 0].tolist() == [6, 8] and kom[1]["AFLT"][7] == C and kom[1]["AFLT"][8] == C and pos[1]["AFLT"][7] == 0.0 and pos[1]["AFLT"][8] == 1.0


def test_dividendy_false_ne_menyaet_sobytie_i_urovni():
    """Без поправки (false) и с ней (true) — те же позиции, те же бары и комиссии; различие только в gross бара с дивидендом."""
    a = zapusk(K.SC, K.SOB_C, False, min_dolya=0.01)[1]
    b = zapusk(K.SC, K.SOB_C, True, min_dolya=0.01)[1]
    for e in (0, 1):
        assert np.array_equal(a[0][e]["AFLT"], b[0][e]["AFLT"]) and np.array_equal(a[2][e]["AFLT"], b[2][e]["AFLT"])
        assert (b[1][e]["AFLT"] - a[1][e]["AFLT"])[[i for i in range(len(K.SC)) if i != 7]].tolist() == pytest.approx([0.0] * (len(K.SC) - 1), abs=1e-13)
        assert (b[1][e]["AFLT"] - a[1][e]["AFLT"])[7] == pytest.approx(L(1 + X2), abs=1e-13)


def test_mutant_dividend_pozicii_otkrytoj_v_den_otsechki_lovitsya():
    nast = zapusk(K.A, SOB, True)[1]
    mut = zapusk(K.A, SOB, True, modul=K.mut("return p_nachalo * dv", "return p_konec * dv"))[1]
    assert nast[1][0]["AFLT"][5] == 0.0 and abs(mut[1][0]["AFLT"][5]) > 1e-4              # вход на закрытии бара отсечки: мутант платит дивиденд
    assert not np.allclose(nast[1][0]["AFLT"], mut[1][0]["AFLT"])


def test_istochnik_bez_tablicy_vyplat_dayot_oshibku():
    """Таблица выплат нужна блоку всегда (и при `dividendy = false`): источник без неё — понятная ошибка, а не молчаливое «событий нет»."""
    df = K.df_iz(K.A)
    ist = signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: K.indeks(N))
    with pytest.raises(ValueError):
        K.baru(ist, K.pravila(), N)
