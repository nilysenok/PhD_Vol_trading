"""K25, G4: `vyhod.max_bar`, бумага без бара в L(W), оба исполнения — известный ответ руками на синтетике `kontr_pr_k25` (состав — `K.VYBOR`).

`max_bar` = 3 (дней в позиции): e = 0 — вход по закрытию пятницы d, дни в позиции: пн (1), вт (2), ср (3) — выход по закрытию среды d + 3; e = 1 — вход по открытию
понедельника d + 1 (день 1), вт, ср (3) — решение по закрытию среды, выход по открытию четверга d + 4. После выхода по времени новая покупка — только в ближайший день
отбора (новая сделка с комиссией). `max_bar` = 7 (> недели): выбранная снова бумага остаётся, счёт дней начинается заново — ALRS (недели 3, 4, 5) держится без выхода.
`max_bar` = 5: в день отбора, когда счёт как раз 5, выбранная снова бумага остаётся (отбор сильнее выхода по времени) — позиции те же, что без `max_bar`.
Бумага без бара в L(W): закрывается на своём первом баре после L(W) (по его закрытию при e = 0, по его открытию при e = 1) и в этот день отбора не выбирается."""
import numpy as np
import pytest

import kontr_pr_k25 as K


def vyhod(m):
    return {"srednyaya": {"tip": "net"}, "max_bar": m}


def raschet(m, e, bary=None):
    pos, gro, kom, sdel = K.baru(K.istochnik(bary), K.pravila("S1", vyhod=vyhod(m)), es=(e,))
    return pos[e], gro[e], kom[e], sdel[e]


def test_max_bar_3_e0_vyhod_cherez_3_dnya_i_noviy_vhod_tolko_v_den_otbora():
    pos, gro, kom, sdel = raschet(3, 0)
    # ALRS: вход 14 (пятница недели 3), выход ср 17; вторая покупка в день отбора 19 (выбрана в неделе 4), выход 22; 24 (неделя 5) — снова вход, выход 27
    assert np.flatnonzero(kom["ALRS"]).tolist() == [14, 17, 19, 22, 24, 27]
    assert pos["ALRS"][15:17].tolist() == [1.0, 1.0] and pos["ALRS"][17] == 0 and pos["ALRS"][18] == 0 and pos["ALRS"][19] == 1
    assert len(sdel["ALRS"][0]) == 3
    assert sum(len(x[0]) for x in sdel.values()) > 9                          # время дробит сделки: больше, чем без max_bar


def test_max_bar_3_e1_vyhod_po_otkrytiyu_chetverga():
    pos, gro, kom, _ = raschet(3, 1)
    assert np.flatnonzero(kom["ALRS"]).tolist() == [15, 18, 20, 23, 25, 28]   # вход пн 15, решение по закрытию ср 17, выход по открытию чт 18
    assert pos["ALRS"][15:18].tolist() == [1.0, 1.0, 1.0] and pos["ALRS"][18] == 0
    R = K.dohodnosti()[1]
    assert gro["ALRS"][15:18].tolist() == pytest.approx(R[15:18], abs=1e-12) and gro["ALRS"][18] == 0


def test_max_bar_7_vybrannaya_snova_ostayotsya_schet_zanovo():
    for e in (0, 1):
        _, _, kom, sdel = raschet(7, e)
        assert np.flatnonzero(kom["ALRS"]).tolist() == [14 + e, 29 + e]       # без счёта заново вышла бы по времени в день 21 (14 + 7)
        assert len(sdel["ALRS"][0]) == 1


def test_max_bar_5_ravno_otsutstviyu_max_bar():
    for e in (0, 1):
        a = raschet(5, e)
        b = K.baru(K.istochnik(), K.pravila("S1"), es=(e,))
        for t in K.TIK:
            assert np.array_equal(a[0][t][:35], b[0][e][t][:35]) and np.allclose(a[2][t][:35], b[2][e][t][:35], atol=0)     # до последнего дня отбора (бар 34)
    assert raschet(5, 0)[0]["AFLT"][39] == 0 and raschet(5, 0)[2]["AFLT"][39] == K.COMM   # после него — выход по времени в неделе 8 (5 дней в позиции)


def bez_bara(t, i):
    bary = K.bary_zn()
    bary[t] = bary[t].drop(index=i).reset_index(drop=True)
    return bary


@pytest.mark.parametrize("e", [0, 1])
def test_bumaga_bez_bara_v_L_W_zakryvaetsya_na_pervom_bare_posle(e):
    """У ALRS нет бара в пятницу недели 5 (день 24); она в позиции с недели 3, в этот день отбора не выбирается и закрывается на понедельнике (день 25 → позиция 24
    в её ряду): по его закрытию (e = 0) или по его открытию (e = 1). В составе недели 5 вместо неё — худшие из остальных."""
    bary = bez_bara("ALRS", 24)
    ist = K.istochnik(bary)
    sost = K.rang_schet.sostav(ist, "S1", K.pravila("S1"), K.TIK, False, "fajl")
    assert sorted(sost[4][2]) == ["HYDR", "LKOH"] and "ALRS" not in sost[4][1]            # неделя 5: ALRS (−6) нет бара — не берётся
    assert K.sostav_pandas(bary, K.indeks())[5] == sost[4][2] or sorted(K.sostav_pandas(bary, K.indeks())[5]) == ["HYDR", "LKOH"]
    pos, gro, kom, sdel = K.baru(ist, K.pravila("S1"), es=(e,), n=len(bary["ALRS"]))
    p, k = pos[e]["ALRS"], kom[e]["ALRS"]
    assert np.flatnonzero(k).tolist() == [14 + e, 24]                         # вход (пятница 14 / понедельник 15); выход на баре 24 (понедельник) — по закрытию или открытию
    assert p[23] == 1 and p[24] == 0                                          # позиция есть на конец четверга, понедельник — закрыта
    assert len(sdel[e]["ALRS"][0]) == 1


def test_bumaga_bez_bara_i_bez_pozicii_nichego_ne_menyaet_v_drugih_bumagah():
    bary = bez_bara("LKOH", 3)                                                 # LKOH не торгуется в день 3 (до первого отбора), остальные — как всегда
    a = K.baru(K.istochnik(bary), K.pravila("S1"), es=(0,), n=40)
    b = K.baru(K.istochnik(), K.pravila("S1"), es=(0,))
    for t in ("AFLT", "ALRS", "HYDR", "IRAO"):
        assert np.array_equal(a[0][0][t], b[0][0][t])
