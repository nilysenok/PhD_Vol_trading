"""K27, G2: решение о входе — `min_dolya` (x = D / P0 >= порога, граница включена), `min_razryv` (r = (P0 − C_t) / D >= порога; ноль и отрицательные допустимы),
`sdvig` (бар решения g + sdvig), фильтры `rynok` и `trend` на баре решения. Известный ответ руками (сценарий А: P0 = 100, D = 2, x = 0,02; закрытия баров 5, 6, 7 — 98, 99, 99,5);
мутант «вход в день g при sdvig = 1» ловится."""
import math

import numpy as np
import pytest

import kontr_pr_k27 as K

N = len(K.A)
SOB = K.vyplaty((4, 2.0))
COMM = K.COMM
# сценарий Н: закрытие бара отсечки выше P0 (101) → r = −0,5; бар 6 открывается выше уровня U = 100
H = K.BAZA + [(99.5, 101.5, 99.0, 101.0), (101.0, 101.5, 100.5, 101.2)] + [(101.2, 101.5, 101.0, 101.3)] * 5


def sdelok(razryv, bary=K.A, sob=SOB, **kw):
    ist = K.istochnik(bary, sob, kw.pop("ind", None))
    pos, gro, kom, sd = K.baru(ist, K.pravila(razryv=razryv, **kw), len(bary))
    return [len(sd[e]["AFLT"][0]) for e in (0, 1)]


@pytest.mark.parametrize("porog,ozh", [(0.0, 1), (0.02, 1), (0.0200001, 0), (0.5, 0)])
def test_min_dolya_granica_vklyuchena(porog, ozh):
    assert sdelok(K.rd(min_dolya=porog)) == [ozh, ozh]


@pytest.mark.parametrize("porog,ozh", [(-5.0, 1), (0.0, 1), (1.0, 1), (1.0000001, 0)])
def test_min_razryv_granica_vklyuchena(porog, ozh):
    """r = (100 − 98) / 2 = 1,0."""
    assert sdelok(K.rd(min_razryv=porog)) == [ozh, ozh]


@pytest.mark.parametrize("porog,ozh", [(-0.5, 1), (-1.0, 1), (-0.4, 0), (0.5, 0)])
def test_min_razryv_otricatelnyj_i_nol(porog, ozh):
    """Закрытие бара отсечки 101 выше P0: r = (100 − 101) / 2 = −0,5 — допустимо при min_razryv <= −0,5; при 0 и 0,5 входа нет."""
    assert sdelok(K.rd(min_razryv=porog), bary=H) == [ozh, ozh]


def test_vhod_pri_zakrytii_vyshe_p0_vyhod_po_otkrytiyu_dvuh_komissij():
    """r = −0,5, U = 100. e = 0: вход по закрытию 101, на баре 6 открытие 101 >= U — выход по открытию, gross 0. e = 1: вход по открытию бара 6 (101 >= U) и выход на том же баре."""
    ist = K.istochnik(H, SOB)
    pos, gro, kom, sd = K.baru(ist, K.pravila(razryv=K.rd(min_razryv=-0.5)), len(H))
    assert list(pos[0]["AFLT"][:8]) == [0, 0, 0, 0, 0, 1, 0, 0] and list(pos[1]["AFLT"][:8]) == [0] * 8
    assert np.allclose(gro[0]["AFLT"], 0.0, atol=1e-15) and np.allclose(gro[1]["AFLT"], 0.0, atol=1e-15)
    assert kom[0]["AFLT"][5] == COMM and kom[0]["AFLT"][6] == COMM and kom[1]["AFLT"][6] == 2 * COMM
    assert sd[0]["AFLT"][0].tolist() == [[5, 1.0, 0.0, 2 * COMM]] and sd[1]["AFLT"][0].tolist() == [[6, 1.0, 0.0, 2 * COMM]]


def test_sdvig_1_reshenie_na_sleduyushchem_bare_izvestnyj_otvet():
    """sdvig = 1: решение на закрытии бара 6 (99): r = (100 − 99) / 2 = 0,5 >= 0,5. e = 0: вход по 99 на баре 6, на баре 7 high 100,5 >= 100 — выход по 100. e = 1: вход по открытию бара 7
    (99), тот же бар — выход по 100."""
    ist = K.istochnik(K.A, SOB)
    pos, gro, kom, sd = K.baru(ist, K.pravila(razryv=K.rd(sdvig=1)), N)
    assert list(pos[0]["AFLT"][:9]) == [0, 0, 0, 0, 0, 0, 1, 0, 0] and not pos[1]["AFLT"].any()
    assert math.isclose(gro[0]["AFLT"][7], math.log(100 / 99), abs_tol=1e-15) and math.isclose(gro[1]["AFLT"][7], math.log(100 / 99), abs_tol=1e-15)
    assert kom[0]["AFLT"][6] == COMM and kom[0]["AFLT"][7] == COMM and kom[1]["AFLT"][7] == 2 * COMM
    assert sd[0]["AFLT"][0].tolist() == [[6, 1.0, gro[0]["AFLT"][7], 2 * COMM]]
    assert sd[1]["AFLT"][0].tolist() == [[7, 1.0, gro[1]["AFLT"][7], 2 * COMM]]


def test_sdvig_reshenie_po_zakrytiyu_bara_resheniya():
    assert sdelok(K.rd(sdvig=1, min_razryv=0.6)) == [0, 0]     # на баре 6 r = 0,5 < 0,6
    assert sdelok(K.rd(sdvig=2)) == [0, 0]                     # на баре 7 закрытие 99,5: r = 0,25 < 0,5
    assert sdelok(K.rd(sdvig=2, min_razryv=0.25)) == [1, 1]
    assert sdelok(K.rd(sdvig=10)) == [0, 0]                    # бара g + 10 в ряду нет — решения нет


def test_mutant_vhod_v_den_g_pri_sdvige_1_lovitsya():
    ist = K.istochnik(K.A, SOB)
    p = K.pravila(razryv=K.rd(sdvig=1))
    nast = K.baru(ist, p, N)
    mut = K.baru(ist, p, N, modul=K.mut("return g + sdvig", "return g"))
    assert nast[0][0]["AFLT"][5] == 0.0 and mut[0][0]["AFLT"][5] == 1.0
    assert not np.array_equal(nast[0][0]["AFLT"], mut[0][0]["AFLT"])


def test_filtr_rynka_na_bare_resheniya():
    zakryt = [1000, 1010, 1020, 1030, 1040, 1000] + [1000] * 6         # бар 5: закрытие индекса 1000 < SMA2 = 1020 — рынок закрыт
    otkryt = [1000, 1010, 1020, 1030, 1040, 1050] + [1050] * 6         # SMA2 = 1045 < 1050 — открыт
    fil = {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 2}}
    assert sdelok(K.rd(), ind=K.indeks(N, zakryt), **fil) == [0, 0]
    assert sdelok(K.rd(), ind=K.indeks(N, otkryt), **fil) == [1, 1]
    assert sdelok(K.rd(), ind=K.indeks(N, zakryt)) == [1, 1]            # без фильтра — вход


def test_filtr_trenda_na_bare_resheniya():
    """po_trendu, SMA3: на баре 5 закрытие 98 < SMA3 = 99,33 — длинная запрещена; при sdvig = 2 на баре 7 закрытие 99,5 >= SMA3 = 98,83 разрешена (но r = 0,25)."""
    tr = {"trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 3}}
    assert sdelok(K.rd(), **tr) == [0, 0]
    assert sdelok(K.rd(sdvig=2, min_razryv=0.0), **tr) == [1, 1]
    assert sdelok(K.rd(sdvig=2, min_razryv=0.0)) == [1, 1]
