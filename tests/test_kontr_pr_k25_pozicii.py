"""K25, G3: позиции, комиссия, дневной net — известный ответ руками (5 бумаг, недели 2…7, состав — `K.VYBOR`). Комиссия только на изменение позиции: выбранная снова
бумага остаётся без сделки. Мутанты «комиссия при сохранении» и «отбор каждый день» ловятся.

Руками (день d — индекс бара, пятницы недели w — 5w − 1): вход по закрытию пятницы отбора, выход по закрытию пятницы следующего отбора. Интервалы (вход, выход):
AFLT (9, 14) (19, 24) (29, —); ALRS (14, 29) — выбрана в неделях 3, 4, 5 подряд, комиссия только при входе и выходе; HYDR (14, 19) (24, 29); IRAO (9, 14) (29, 34); LKOH (34, —).
Позиции на конец недели 8 открыты у AFLT и LKOH (неделя 8 не закрыта — отбора нет)."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k25 as K

INTERVALY = {"AFLT": [(9, 14), (19, 24), (29, None)], "ALRS": [(14, 29)], "HYDR": [(14, 19), (24, 29)], "IRAO": [(9, 14), (29, 34)], "LKOH": [(34, None)]}
R = K.dohodnosti()


def ozhidanie(t, e):
    """(pos, gross, kom) по барам из интервалов и дневных доходностей R (простой цикл, не код движка)."""
    pos, gro, kom = np.zeros(K.N), np.zeros(K.N), np.zeros(K.N)
    j = K.TIK.index(t)
    for vh, vyh in INTERVALY[t]:
        a = vh + e                                          # e = 1: вход по открытию следующего бара (первый бар в позиции)
        b = K.N - 1 if vyh is None else vyh                 # последний бар, доход которого получен
        pos[a:K.N if vyh is None else vyh + e] = 1.0       # позиция на конец бара: после выхода по закрытию (e = 0) — 0 на баре выхода, по открытию (e = 1) — 0 с бара выхода
        for d in range(vh + 1, b + 1):
            gro[d] = R[j][d]
        kom[a] += K.COMM
        if vyh is not None:
            kom[vyh + e] += K.COMM
    return pos, gro, kom


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("t", K.TIK)
def test_pozicii_gross_komissiya_izvestnyj_otvet(e, t):
    pos, gro, kom, sdel = K.baru(K.istochnik(), K.pravila("S1"))
    op, og, ok = ozhidanie(t, e)
    assert np.allclose(pos[e][t], op, atol=0), (t, e)
    assert np.allclose(gro[e][t], og, atol=1e-12)
    assert np.allclose(kom[e][t], ok, atol=1e-15)
    assert len(sdel[e][t][0]) == len(INTERVALY[t])


def test_komissiya_tolko_na_izmenenie_vybrannaya_snova_ne_platit():
    _, _, kom, _ = K.baru(K.istochnik(), K.pravila("S1"), es=(0,))
    assert np.flatnonzero(kom[0]["ALRS"]).tolist() == [14, 29]                   # недели 4 и 5: ALRS выбрана снова — без комиссии
    summa = sum(float(kom[0][t].sum()) for t in K.TIK)
    assert summa == pytest.approx(K.COMM * (2 * 9 - 2), abs=1e-15)               # 9 сделок; у AFLT и LKOH последняя открыта — без выхода


def test_dnevnoj_net_i_sdelki_cherez_schitat_variant():
    v = K.variant_()
    rez = K.schitat(K.istochnik(), v)
    for e in (0, 1):
        for sid in ("S1",):
            rs = getattr(rez[e], sid)
            assert len(rs.sdelki) == 9
            for t in K.TIK:
                _, og, ok = ozhidanie(t, e)
                dni = pd.DatetimeIndex(rs.ryady[t]["dni"])
                assert np.allclose(rs.ryady[t]["net"], (og - ok)[: len(dni)], atol=1e-12)
    s0 = rez[0].S1.sdelki
    assert s0[:, 2].sum() == pytest.approx(sum(5 * K.M[w][j] * 0.001 for t, iv in INTERVALY.items() for j in [K.TIK.index(t)]
                                                for vh, vy in iv for w in range(vh // 5 + 2, (vy if vy else K.N - 1) // 5 + 2)), abs=1e-12)


@pytest.mark.parametrize("imya", ["komissiya_pri_sohranenii", "otbor_kazhdyj_den"])
def test_mutanty_lovyatsya(imya, monkeypatch):
    rs, _ = K.s_mutantom(imya, monkeypatch)
    ist = K.istochnik()
    pos, gro, kom, sdel = rs.baru(ist, "S1", K.pravila("S1"), (0, 1), K.TIK, K.COMM, 0, False, "fajl", {t: (0, K.N) for t in K.TIK})
    nepravil = 0
    for e in (0, 1):
        for t in K.TIK:
            op, og, ok = ozhidanie(t, e)
            nepravil += int(not (np.allclose(pos[e][t], op) and np.allclose(kom[e][t], ok, atol=1e-15)))
    assert nepravil > 0
