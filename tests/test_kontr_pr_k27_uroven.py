"""K27, G3: выход `uroven` — U = P0 − (1 − cel)·D в неисправленных ценах; срабатывает при high >= U, исполнение по U, бар открылся выше U — по открытию; проверка — с бара после входа
при «закрытии t» и с бара входа при «открытии t+1» (открытие >= U — вход и выход на одном баре, две комиссии). Известные ответы руками. Мутанты «выход по закрытию вместо high»
и «уровень в исправленных ценах» ловятся."""
import math

import numpy as np

import kontr_pr_k27 as K

N = len(K.A)
SOB = K.vyplaty((4, 2.0))
C = K.COMM
L = math.log
# сценарий Г: на баре 6 открытие 100,4 выше U = 100
G = K.BAZA + [(97.5, 98.5, 97.0, 98.0), (100.4, 101.0, 100.2, 100.8)] + [(100.8, 101.0, 100.5, 100.8)] * 5
# сценарий Д: две выплаты (бар отсечки второй — 7, D2 = 1); high бара 6 = 100,5 >= U = 100 в неисправленных ценах, в исправленных (×98/99) — 99,48 < U
D = K.BAZA + [(97.5, 98.5, 97.0, 98.0), (98.5, 100.5, 98.0, 99.0), (98.1, 98.9, 97.8, 98.4)] + [(98.4, 98.9, 98.0, 98.5)] * 4
SOB_D = K.vyplaty((4, 2.0), (6, 1.0))


def zapusk(bary, sob, razryv=None, div=False, modul=None, **kw):
    ist = K.istochnik(bary, sob)
    return K.baru(ist, K.pravila(razryv=razryv, **kw), len(bary), div=div, modul=modul)


def test_uroven_izvestnyj_otvet_oba_ispolneniya():
    """А: e = 0 — вход по закрытию 98 (бар 5), бар 6: gross ln(99/98), бар 7 high 100,5 >= 100 — выход по 100: gross ln(100/99). e = 1 — вход по открытию бара 6 (98,5): gross бара 6
    ln(99/98,5); бар 7 — выход по 100 (gross ln(100/99))."""
    pos, gro, kom, sd = zapusk(K.A, SOB)
    assert list(pos[0]["AFLT"]) == [0] * 5 + [1, 1] + [0] * 5 and list(pos[1]["AFLT"]) == [0] * 6 + [1] + [0] * 5
    g0, g1 = gro[0]["AFLT"], gro[1]["AFLT"]
    assert math.isclose(g0[6], L(99 / 98), abs_tol=1e-15) and math.isclose(g0[7], L(100 / 99), abs_tol=1e-15)
    assert math.isclose(g1[6], L(99 / 98.5), abs_tol=1e-15) and math.isclose(g1[7], L(100 / 99), abs_tol=1e-15)
    assert np.count_nonzero(g0) == 2 and np.count_nonzero(g1) == 2
    assert [i for i in range(N) if kom[0]["AFLT"][i]] == [5, 7] and [i for i in range(N) if kom[1]["AFLT"][i]] == [6, 7]
    assert sd[0]["AFLT"][0].tolist() == [[5, 1.0, g0[6] + g0[7], 2 * C]] and sd[1]["AFLT"][0].tolist() == [[6, 1.0, g1[6] + g1[7], 2 * C]]
    assert math.isclose(g0.sum(), L(100 / 98), abs_tol=1e-14) and math.isclose(g1.sum(), L(100 / 98.5), abs_tol=1e-14)


def test_cel_polovina_uroven_99():
    """cel = 0,5: U = 100 − 0,5·2 = 99; high бара 6 = 99,5 >= 99 — выход по 99 (открытие 98,5 ниже U). e = 1: вход по 98,5 и выход по 99 на баре 6, две комиссии."""
    pos, gro, kom, sd = zapusk(K.A, SOB, K.rd(cel=0.5))
    assert math.isclose(gro[0]["AFLT"][6], L(99 / 98), abs_tol=1e-15) and pos[0]["AFLT"][6] == 0.0 and kom[0]["AFLT"][6] == C
    assert math.isclose(gro[1]["AFLT"][6], L(99 / 98.5), abs_tol=1e-15) and pos[1]["AFLT"][6] == 0.0 and kom[1]["AFLT"][6] == 2 * C
    assert not gro[0]["AFLT"][7:].any() and not gro[1]["AFLT"][7:].any()


def test_bar_otkrylsya_vyshe_urovnya_vyhod_po_otkrytiyu():
    """Г: e = 0 — вход 98, бар 6 открылся выше U = 100 (100,4): выход по открытию, gross ln(100,4/98). e = 1 — вход по открытию бара 6 (100,4 >= U): вход и выход на одном баре по одной
    цене, gross 0, две комиссии."""
    pos, gro, kom, sd = zapusk(G, SOB)
    assert math.isclose(gro[0]["AFLT"][6], L(100.4 / 98), abs_tol=1e-15) and pos[0]["AFLT"][6] == 0.0 and kom[0]["AFLT"][5:7].tolist() == [C, C]
    assert gro[1]["AFLT"][6] == 0.0 and pos[1]["AFLT"][6] == 0.0 and kom[1]["AFLT"][6] == 2 * C and not pos[1]["AFLT"].any()
    assert sd[1]["AFLT"][0].tolist() == [[6, 1.0, 0.0, 2 * C]]


def test_mutant_vyhod_po_zakrytiyu_vmesto_high_lovitsya():
    nast = zapusk(K.A, SOB)
    mut = zapusk(K.A, SOB, modul=K.mut("vys[t] >= U", "zakr[t] >= U"))        # закрытие бара 7 = 99,5 < U — выхода нет
    assert nast[0][0]["AFLT"][7] == 0.0 and mut[0][0]["AFLT"][7] == 1.0 and mut[0][1]["AFLT"][7] == 1.0


def test_uroven_v_neispravlennyh_cenah_pri_dividendah():
    """Д с dividendy = true: после второй отсечки цены бара 6 в исправленном ряду ×98/99, high 99,48 < 100, но выход по неисправленному high 100,5 >= 100 — на баре 6 по U = 100 (в ряду дохода
    100·98/99); gross = ln(100/98) при обоих определениях и обоих исполнениях."""
    for div in (False, True):
        pos, gro, kom, sd = zapusk(D, SOB_D, div=div)
        assert list(pos[0]["AFLT"][:8]) == [0, 0, 0, 0, 0, 1, 0, 0]
        assert math.isclose(gro[0]["AFLT"].sum(), L(100 / 98), abs_tol=1e-13)
        assert math.isclose(gro[1]["AFLT"].sum(), L(100 / 98.5), abs_tol=1e-13) and kom[1]["AFLT"][6] == 2 * C
        assert len(sd[0]["AFLT"][0]) == 1 and len(sd[1]["AFLT"][0]) == 1          # вторая выплата (x = 0,0101 < min_dolya) входа не даёт


def test_mutant_uroven_v_ispravlennyh_cenah_lovitsya():
    nast = zapusk(D, SOB_D, div=True)
    mut = zapusk(D, SOB_D, div=True, modul=K.mut("vys, otk, zakr = raw.h, raw.o, raw.c", "vys, otk, zakr = vh.h, vh.o, raw.c"))
    assert nast[0][0]["AFLT"][6] == 0.0 and mut[0][0]["AFLT"][6] == 1.0          # мутант не видит касания уровня и держит позицию
    assert not np.allclose(nast[1][0]["AFLT"], mut[1][0]["AFLT"])
