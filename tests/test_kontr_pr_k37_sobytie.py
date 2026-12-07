"""K37, поле `dop.sobytie`: известные ответы — границы окна отсечки включены с обеих сторон (g − `do` и g + `posle`), бар отсечки входит в окно, обе стороны, бумага без выплат не затронута, выплата
вне ряда не используется; даты — из таблицы дивидендов источника. Дневной движок: 40 дневных баров, сигнал базы (z цены, окно 20, порог 2,0) — на баре 25 (закрытие 90 / 110)."""
import numpy as np
import pytest

import kontr_pr_k36 as K36
import kontr_pr_k37 as H
from moex_volatility.kontr.pravila import signaly, sobytie, variant

T = 25
SOB = {"do": 3, "posle": 2}


def gotov(c25, g, dop=SOB, tiker="AFLT", sdvig=0):
    """Nabor бумаги AFLT: дневные бары (бар 25 закрывается в c25); отсечка — бар g (последний день с дивидендом — бар g − 1); g = None — выплат нет."""
    df = K36.df_bary(K36.bary_t((100.0, max(100.0, c25), min(100.0, c25), c25)))
    dni = [np.datetime64(d, "D") for d in df["datetime"]]
    tab = {} if g is None else {"AFLT": [(dni[g - 1 + sdvig], 1.0)]}
    p = K36.pravilo({"sobytie": dop} if dop else None)
    ist = signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: None, tab)
    return signaly.gotovit(ist, tiker, "S1", p)


def mozhno(nab):
    return int(nab.sig[T])


@pytest.mark.parametrize("c25,storona", [(90.0, 1), (110.0, -1)])
def test_bez_sobytiya_signal_est_obe_storony(c25, storona):
    assert mozhno(gotov(c25, 40, dop=None)) == storona and mozhno(gotov(c25, None)) == storona        # без поля / без выплат


@pytest.mark.parametrize("c25,storona", [(90.0, 1), (110.0, -1)])
def test_granicy_okna_vklyucheny_s_obeih_storon(c25, storona):
    """do = 3, posle = 2: окно g − 3 … g + 2. Сигнал на баре 25: g = 28 (25 = g − 3 — граница) закрыт, g = 29 (25 < g − 3) открыт; g = 23 (25 = g + 2 — граница) закрыт, g = 22 (25 > g + 2) открыт."""
    assert mozhno(gotov(c25, 28)) == 0 and mozhno(gotov(c25, 29)) == storona
    assert mozhno(gotov(c25, 23)) == 0 and mozhno(gotov(c25, 22)) == storona
    assert mozhno(gotov(c25, 25)) == 0                                                                   # сам бар отсечки в окне
    assert mozhno(gotov(c25, 26)) == 0 and mozhno(gotov(c25, 24)) == 0


def test_do_posle_nuli_okno_tolko_bar_otsechki():
    z = {"do": 0, "posle": 0}
    assert mozhno(gotov(90.0, 25, z)) == 0 and mozhno(gotov(90.0, 24, z)) == 1 and mozhno(gotov(90.0, 26, z)) == 1
    assert mozhno(gotov(90.0, 24, {"do": 0, "posle": 1})) == 0 and mozhno(gotov(90.0, 26, {"do": 1, "posle": 0})) == 0


def test_otsechka_vne_ryada_ne_ispolzuetsya_i_tablica_chuzhoj_bumagi_ne_vliyaet():
    nab = gotov(90.0, 28, tiker="AFLT")
    assert mozhno(nab) == 0
    df = K36.df_bary(K36.bary_t((100.0, 100.0, 90.0, 90.0)))
    dni = [np.datetime64(d, "D") for d in df["datetime"]]
    ist = signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: None, {"AFLT": [(np.datetime64("2030-01-01", "D"), 1.0)], "ALRS": [(dni[27], 1.0)]})
    assert int(signaly.gotovit(ist, "AFLT", "S1", K36.pravilo({"sobytie": SOB})).sig[T]) == 1       # отсечка после ряда и чужая бумага — окна нет
    ist = signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: None, {"AFLT": [(np.datetime64("2019-12-01", "D"), 1.0)]})
    assert int(signaly.gotovit(ist, "AFLT", "S1", K36.pravilo({"sobytie": SOB})).sig[T]) == 1       # отсечка до первого бара (g = 0) не используется


def test_okno_napryamuyu_mnogo_vyplat_i_granicy_ryada():
    dni = np.array([np.datetime64("2020-01-01", "D") + i for i in range(10)])
    o = sobytie.Sobytie(2, 1)
    v = sobytie.okno(dni, [(dni[3], 1.0), (dni[7], 1.0)], o)                       # g = 4 и g = 8: окна 2…5 и 6…9
    assert v.tolist() == [False, False, True, True, True, True, True, True, True, True]
    v = sobytie.okno(dni, [(dni[8], 1.0)], o)                                      # g = 9: окно 7…9 (за рядом обрезано)
    assert np.flatnonzero(v).tolist() == [7, 8, 9]
    assert not sobytie.okno(dni, [(dni[9], 1.0)], o).any()                         # g = 10 = n: бара отсечки в ряду нет — не используется
    assert not sobytie.okno(dni, [(np.datetime64("2019-12-01", "D"), 1.0)], o).any()


def test_istochnik_bez_tablicy_oshibka():
    df = K36.df_bary(K36.bary_t((100.0, 100.0, 90.0, 90.0)))
    ist = signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: None)
    with pytest.raises(ValueError, match="дивиденд"):
        signaly.gotovit(ist, "AFLT", "S1", K36.pravilo({"sobytie": SOB}))
