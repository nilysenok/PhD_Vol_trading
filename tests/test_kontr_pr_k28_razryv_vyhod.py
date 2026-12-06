"""K28, G4: блок `razryv_otkr` — выход по уровню `cel` внутри бара (цена U; бар открылся за уровнем — по открытию), по времени, «что раньше», запасной бар, вход и выход на одном баре,
позиция через ночь не переносится, при `dividendy = true` разрыв отсечки сигналом не считается; мутанты «позиция переносится через ночь», «уровень от закрытия дня D вместо C(D−1)».
Известные ответы — руками: O = 95, C(D−1) = 101, U = O + cel·(C(D−1) − O)."""
import numpy as np
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import razryv_otkr, signaly
from test_kontr_pr_k28_razryv import dni_


def den(bar2, hv=None):
    """День D: бар 0 (95; 95,5; 94,5; 95,2), бар 1 (95,2; 96; 95; 95,8), бар 2 = bar2, далее плоские 96 (бары 3…10: закрытия 96,0 … 96,0), бар 11 — 96,0; hv — {индекс бара: бар}."""
    b = [(95.0, 95.5, 94.5, 95.2), (95.2, 96.0, 95.0, 95.8), bar2] + K.pl(96.0, 9)
    for i, v in (hv or {}).items():
        b[i] = v
    return b


def sd(d6, blok, e=0, d7=None, **kw):
    ist = K.istochnik(dni_(d6, d7))
    x = K.baru(ist, K.pravila("razryv_otkr", blok, napravleniya="obe"), razryv_otkr, **kw)
    return ist, x, x[3][e]["AFLT"][0]


@pytest.mark.parametrize("e,vhod", [(0, 95.0), (1, 95.2)])
@pytest.mark.parametrize("cel,bar2,cena", [
    (1.0, (95.8, 101.5, 95.5, 100.0), 101.0),         # U = 101: high 101,5 >= U — по U
    (0.5, (95.8, 101.5, 95.5, 100.0), 98.0),          # U = 98
    (0.5, (99.0, 100.0, 98.5, 99.5), 99.0),           # бар открылся выше U = 98 — по открытию
    (None, (95.8, 101.5, 95.5, 100.0), 96.0),         # уровня нет — по закрытию дня (96)
])
def test_uroven_vnutri_bara(e, vhod, cel, bar2, cena):
    """Длинная: выход по уровню на баре 2 (бар 74): цена U, если бар открылся ниже U; цена открытия, если выше; без `cel` — по закрытию последнего бара."""
    ist, x, tr = sd(den(bar2), K.ro(cel=cel), e)
    assert tr.tolist() == [[72.0 + e, 1.0, pytest.approx(np.log(cena / vhod)), 2 * K.COMM]]
    ix = np.flatnonzero(x[2][e]["AFLT"])[-1]
    assert ix == (74 if cel is not None else 83)


@pytest.mark.parametrize("bar2,cena", [((102.0, 103.0, 100.5, 101.5), 101.0), ((100.0, 100.5, 99.0, 100.0), 100.0)])
def test_uroven_korotkoj(bar2, cena):
    """Короткая (O = 108, U = 101): low <= U — по U (бар открылся выше U); бар открылся ниже U — по открытию 100; доход −ln(выход / вход)."""
    d6 = [(108.0, 108.5, 107.0, 107.5), (107.5, 108.0, 106.0, 106.5), bar2] + K.pl(106.5, 9)
    _, _, tr = sd(d6, K.ro(cel=1.0), 0, K.pl(103.0))
    assert tr.tolist() == [[72.0, -1.0, pytest.approx(-np.log(cena / 108.0)), 2 * K.COMM]]


def test_vhod_i_vyhod_na_odnom_bare():
    """Уровень достигнут на баре входа: «закрытие t» — вход 95 и выход по U = 101 на баре 72 (комиссия двух сделок на баре); «открытие t+1» — вход по открытию бара 1 (100), выход там же по U = 101."""
    d6 = [(95.0, 101.5, 94.5, 100.0), (100.0, 101.2, 99.0, 100.5)] + K.pl(100.5, 10)
    for e, vhod, bar in ((0, 95.0, 72), (1, 100.0, 73)):
        ist, x, tr = sd(d6, K.ro(cel=1.0), e)
        assert tr.tolist() == [[float(bar), 1.0, pytest.approx(np.log(101.0 / vhod)), 2 * K.COMM]]
        assert x[2][e]["AFLT"][bar] == 2 * K.COMM and not x[0][e]["AFLT"].any()


def test_vyhod_po_vremeni_zapasnoj_bar_i_chto_ranshe():
    """«10:40» (бар 5): выход по закрытию бара 5; нет бара 5 — по закрытию бара 4; уровень раньше времени — по уровню (бар 2), время раньше уровня (бар 8) — по времени; 09:50 при e = 1 — на баре входа."""
    d6 = den((95.8, 96.0, 95.8, 96.0), {3: (96.0, 96.2, 96.0, 96.2), 4: (96.2, 96.4, 96.2, 96.4), 5: (96.4, 96.8, 96.4, 96.8)})
    assert sd(d6, K.ro(vyhod_vremya="10:40"))[2][0][2] == pytest.approx(np.log(96.8 / 95.0))
    df = K.df_iz(dni_(d6)).drop(index=[6 * 12 + 5]).reset_index(drop=True)
    ist = signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: K.indeks_df(8), None)
    x = K.baru(ist, K.pravila("razryv_otkr", K.ro(vyhod_vremya="10:40")), razryv_otkr)
    assert x[3][0]["AFLT"][0][0][2] == pytest.approx(np.log(96.4 / 95.0))
    ran = den((95.8, 101.5, 95.5, 100.0))
    assert sd(ran, K.ro(cel=1.0, vyhod_vremya="10:40"))[2][0][2] == pytest.approx(np.log(101.0 / 95.0))
    pozdno = den((95.8, 96.0, 95.8, 96.0), {8: (96.0, 101.5, 96.0, 100.0)})
    assert sd(pozdno, K.ro(cel=1.0, vyhod_vremya="10:40"))[2][0][2] == pytest.approx(np.log(96.0 / 95.0))
    assert sd(ran, K.ro(vyhod_vremya="09:50"), 1)[2][0][2] == pytest.approx(np.log(95.8 / 95.2))        # выход по закрытию бара входа (прочтение 3)


def test_pozitsiya_ne_perenositsya_cherez_noch_i_mutant():
    """Без уровня и времени позиция закрывается по закрытию L(D) = 96; день 7 (плоский 99) дохода не даёт и позиции нет. Мутант «позиция переносится через ночь» (выход на 14 баров позже) — ловится."""
    d6 = den((95.8, 96.0, 95.8, 96.0))
    ist, x, tr = sd(d6, K.ro(), 0, K.pl(99.0))
    assert tr[0][2] == pytest.approx(np.log(96.0 / 95.0)) and not x[0][0]["AFLT"][83:].any() and K.dnevnoj(ist, x, 0)["2015-01-14"] == 0.0
    mut = K.mut(razryv_otkr, "x = max(f if x is None else x, ie)", "x = min(max(f if x is None else x, ie) + 14, vh.n - 1)")
    gryaz = K.baru(K.istochnik(dni_(d6, K.pl(99.0))), K.pravila("razryv_otkr", K.ro(), napravleniya="obe"), mut)[3][0]["AFLT"][0]
    assert gryaz[0][2] == pytest.approx(np.log(99.0 / 95.0)) and gryaz[0][2] != pytest.approx(tr[0][2])


def test_mutant_uroven_ot_zakrytiya_dnya_d():
    """Мутант «уровень от закрытия дня D вместо C(D−1)»: U = 95 + 1·(96 − 95) = 96 вместо 101 — выход по U = 96 (high бара 2 — 101,5) вместо 101, результат другой — ловится."""
    d6 = den((95.8, 101.5, 95.5, 96.0))
    mut = K.mut(razryv_otkr, "cp = d.cl[k - 1]", "cp = d.cl[k]")
    chisto = sd(d6, K.ro(cel=1.0))[2][0][2]
    gryaz = K.baru(K.istochnik(dni_(d6)), K.pravila("razryv_otkr", K.ro(cel=1.0), napravleniya="obe"), mut)[3][0]["AFLT"][0][0][2]
    assert chisto == pytest.approx(np.log(101.0 / 95.0)) and gryaz == pytest.approx(np.log(96.0 / 95.0))


def test_dividend_otsechki_dnya_d_ne_signaliziruet_i_ne_nachislyaetsya():
    """Ряд скорректирован (`dividendy = true`): выплата 1,5 руб., отсечка — день D: разрыв O = 99 от C(D−1) = 101 за вычетом дивиденда (≈ −0,5 %) сигналом не считается; без поправки — сигнал есть.
    При открытии 94 сделка есть, и дивиденд ей не начисляется (позиции на начало бара отсечки нет): gross = ln(96/94)."""
    sob = K.vyplaty((5, 1.5))
    d_slab = [(99.0, 99.0, 99.0, 99.0)] + K.pl(99.0, 10) + [(99.0, 99.0, 99.0, 99.0)]
    for div, est in ((False, True), (True, False)):
        ist = K.istochnik(dni_(d_slab), sob=sob)
        x = K.baru(ist, K.pravila("razryv_otkr", K.ro(), napravleniya="obe"), razryv_otkr, div=div)
        assert (72.0 in x[3][0]["AFLT"][0][:, 0]) == est
    d_sil = [(94.0, 94.0, 94.0, 94.0)] + K.pl(94.0, 10) + [(94.0, 96.0, 94.0, 96.0)]
    ist = K.istochnik(dni_(d_sil), sob=sob)
    tr = K.baru(ist, K.pravila("razryv_otkr", K.ro(), napravleniya="obe"), razryv_otkr, div=True)[3][0]["AFLT"][0]
    assert tr[0][0] == 72.0 and tr[0][2] == pytest.approx(np.log(96.0 / 94.0))
