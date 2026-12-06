"""K27, G4: выход `srednyaya` — неисправленное закрытие >= SMA неисправленных закрытий за `okno` баров ≤ этого бара, проверка с бара после бара решения; выход по времени `max_bar`
(при «закрытии t» бар входа не считается, при «открытии t+1» первый бар входа считается); новая отсечка во время позиции позицию не меняет, событие при открытой позиции входа не даёт.
Известные ответы руками. Мутант «средняя по исправленным ценам» ловится."""
import math

import numpy as np

import kontr_pr_k27 as K

L = math.log
C = K.COMM
SOB = K.vyplaty((4, 2.0))
# М: вход на закрытии бара 5 (98); okno = 3: SMA3 бара 6 = (100 + 98 + 98,9) / 3 = 98,97 > 98,9 — выхода нет; SMA3 бара 7 = (98 + 98,9 + 99,4) / 3 = 98,77 <= 99,4 — выход
M = K.BAZA + [(97.5, 98.5, 97.0, 98.0), (98.0, 99.0, 97.8, 98.9), (98.9, 99.6, 98.7, 99.4), (99.4, 99.6, 99.0, 99.2)] + [(99.2, 99.5, 99.0, 99.2)] * 3
# Н: закрытие бара отсечки выше P0 (r = −0,25; min_razryv = −1); okno = 2: на баре 5 SMA2 = 100,25 <= 100,5 — но бар решения не проверяется; бар 6: 100,35 > 100,2; бар 7: 100,5 <= 100,8
Nn = K.BAZA + [(99.0, 101.0, 98.8, 100.5), (100.5, 101.0, 100.0, 100.2), (100.2, 100.9, 100.0, 100.8), (100.8, 101.0, 100.5, 100.9)] + [(100.9, 101.0, 100.5, 100.9)] * 3
# Т (время): high ниже U = 100 всё время, без разрывов
T = K.BAZA + [(97.5, 98.5, 97.0, 98.0), (98.0, 98.7, 98.0, 98.4), (98.4, 98.7, 98.0, 98.2), (98.2, 98.9, 98.0, 98.6), (98.6, 98.9, 98.0, 98.1), (98.1, 98.6, 98.0, 98.3)] + [(98.3, 98.5, 98.0, 98.3)] * 2


def zapusk(bary, sob, razryv, div=False, modul=None, **kw):
    ist = K.istochnik(bary, sob)
    return K.baru(ist, K.pravila(razryv=razryv, **kw), len(bary), div=div, modul=modul)


def test_srednyaya_izvestnyj_otvet():
    """e = 0: выход по закрытию бара 7 (99,4); e = 1: вход по открытию бара 6 (98), выход решён на закрытии 7 и исполнен по открытию бара 8 (99,4 — gross бара 8 нулевой)."""
    pos, gro, kom, sd = zapusk(M, SOB, K.rd("srednyaya", okno=3))
    g0, g1 = gro[0]["AFLT"], gro[1]["AFLT"]
    assert list(pos[0]["AFLT"][:9]) == [0] * 5 + [1, 1, 0, 0] and list(pos[1]["AFLT"][:9]) == [0] * 6 + [1, 1, 0]
    assert math.isclose(g0[6], L(98.9 / 98), abs_tol=1e-15) and math.isclose(g0[7], L(99.4 / 98.9), abs_tol=1e-15) and np.count_nonzero(g0) == 2
    assert math.isclose(g1[6], L(98.9 / 98), abs_tol=1e-15) and math.isclose(g1[7], L(99.4 / 98.9), abs_tol=1e-15) and g1[8] == 0.0 and np.count_nonzero(g1) == 2
    assert [i for i in range(len(M)) if kom[0]["AFLT"][i]] == [5, 7] and [i for i in range(len(M)) if kom[1]["AFLT"][i]] == [6, 8]
    assert sd[0]["AFLT"][0].tolist() == [[5, 1.0, g0.sum(), 2 * C]] and sd[1]["AFLT"][0].tolist() == [[6, 1.0, g1.sum(), 2 * C]]


def test_srednyaya_ne_proveryaetsya_na_bare_resheniya():
    """Н: на баре решения 5 закрытие 100,5 уже >= SMA2 = 100,25, но позиции ещё нет — проверка со следующего бара; выход на баре 7."""
    pos, gro, kom, sd = zapusk(Nn, SOB, K.rd("srednyaya", okno=2, min_razryv=-1.0))
    assert list(pos[0]["AFLT"][:9]) == [0] * 5 + [1, 1, 0, 0] and list(pos[1]["AFLT"][:9]) == [0] * 6 + [1, 1, 0]
    assert math.isclose(gro[0]["AFLT"][6], L(100.2 / 100.5), abs_tol=1e-15) and math.isclose(gro[0]["AFLT"][7], L(100.8 / 100.2), abs_tol=1e-15)
    assert gro[1]["AFLT"][8] == 0.0 and kom[1]["AFLT"][8] == C                       # открытие бара 8 = закрытие бара 7 = 100,8 — выход без дохода


def test_srednyaya_bez_polnogo_okna_ne_vyhodit():
    """okno = 250 > числа баров: средней нет — выхода по средней нет, позиция живёт до max_bar."""
    pos, gro, kom, sd = zapusk(M, SOB, K.rd("srednyaya", okno=250), max_bar=2)
    assert list(pos[0]["AFLT"][:9]) == [0] * 5 + [1, 1, 0, 0]                       # вышла по времени на закрытии бара 7 (2 бара)


def test_mutant_srednyaya_po_ispravlennym_cenam_lovitsya():
    """При dividendy = true цены бара 4 и раньше в исправленном ряду ×0,98: SMA3 бара 6 = (98 + 98 + 98,9) / 3 = 98,3 < 98,9 — мутант выходит на баре 6, настоящий код держит."""
    nast = zapusk(M, SOB, K.rd("srednyaya", okno=3), div=True)
    mut = zapusk(M, SOB, K.rd("srednyaya", okno=3), div=True, modul=K.mut("vys, otk, zakr = raw.h, raw.o, raw.c", "vys, otk, zakr = raw.h, raw.o, vh.c"))
    assert list(nast[0][0]["AFLT"][:9]) == [0] * 5 + [1, 1, 0, 0]
    assert mut[0][0]["AFLT"][6] == 0.0 and not np.array_equal(nast[0][0]["AFLT"], mut[0][0]["AFLT"])


def test_max_bar_derzhit_rovno_stolko_bar_izvestnyj_otvet():
    """max_bar = 3, уровень недостижим. e = 0: вход по закрытию бара 5, доход баров 6, 7, 8, выход по закрытию бара 8 (98,6). e = 1: вход по открытию бара 6, баров в позиции 6, 7, 8 (первый
    бар входа считается), выход решён на закрытии бара 8 и исполнен по открытию бара 9 (98,6)."""
    pos, gro, kom, sd = zapusk(T, SOB, K.rd(), max_bar=3)
    g0, g1 = gro[0]["AFLT"], gro[1]["AFLT"]
    assert list(pos[0]["AFLT"][:10]) == [0] * 5 + [1, 1, 1, 0, 0] and list(pos[1]["AFLT"][:10]) == [0] * 6 + [1, 1, 1, 0]
    assert math.isclose(g0.sum(), L(98.6 / 98), abs_tol=1e-14) and math.isclose(g1.sum(), L(98.6 / 98), abs_tol=1e-14)
    assert [i for i in range(len(T)) if kom[0]["AFLT"][i]] == [5, 8] and [i for i in range(len(T)) if kom[1]["AFLT"][i]] == [6, 9]
    assert len(sd[0]["AFLT"][0]) == 1 and len(sd[1]["AFLT"][0]) == 1


def test_max_bar_1():
    pos, gro, kom, sd = zapusk(T, SOB, K.rd(), max_bar=1)
    assert list(pos[0]["AFLT"][:8]) == [0] * 5 + [1, 0, 0] and list(pos[1]["AFLT"][:8]) == [0] * 6 + [1, 0]


Sc, SOB_C = K.SC, K.SOB_C          # сценарий С — в `kontr_pr_k27.py`


def test_sobytie_pri_otkrytoj_pozicii_vhoda_ne_daet_i_ne_povtoryaetsya():
    for div in (False, True):
        pos, gro, kom, sd = zapusk(Sc, SOB_C, K.rd(min_dolya=0.01), div=div)
        assert list(pos[0]["AFLT"][:9]) == [0] * 5 + [1, 1, 1, 0] and list(pos[1]["AFLT"][:9]) == [0] * 6 + [1, 1, 0]
        assert len(sd[0]["AFLT"][0]) == 1 and len(sd[1]["AFLT"][0]) == 1             # после выхода на баре 8 второе событие входа не даёт
        assert [i for i in range(len(Sc)) if kom[0]["AFLT"][i]] == [5, 8]
    pos, gro, kom, sd = zapusk(Sc, SOB_C, K.rd(min_dolya=0.01), div=False)
    assert math.isclose(gro[0]["AFLT"].sum(), L(100 / 98), abs_tol=1e-13)             # без дивидендов: ln(100/98), позиция новую отсечку «не замечает»
