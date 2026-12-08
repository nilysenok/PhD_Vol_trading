"""K54: блок `polosa_chas` — известные ответы на руках (polosa и z, обе стороны, оба исполнения), сверка с независимой формулой на случайных рядах (в том числе с неполными часами), окно сквозное через дни,
текущий бар вне окна, время сигнала, последний бар дня, одна позиция, `maks_signalov`, `zapret_korotkih`, `napravleniya`, расчёт позиций. Сети и настоящих данных нет."""
import math
import statistics

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k54 as T
from moex_volatility.kontr.pravila import polosa_chas, vnutridnevnye as vn

ZIG = [100, 101, 100, 101, 100, 101, 100, 101, 100]
D0 = T.den_chasov(ZIG)


def dolgaya(izm=None):
    """День 1: часы 10…14 как в истории, 15:00 — провал до 90 (дальше 90), в 16:20 high 96 (цель U = 95,2); izm — замены баров."""
    return T.den_chasov([100, 101, 100, 101, 100, 90, 90, 90, 90], izm={(6, 2): (90, 96, 90, 90), **(izm or {})})


def signaly(dd, p, start="2015-01-05"):
    """{(день, час): (сторона, база цели)} по коду."""
    vh = T.istochnik(dd, None, None, start).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    ch, dl, kr, baza = polosa_chas.signal(vh, vn.Dni(vh), p.polosa_chas)
    return {(int(ch.den[j]), int(ch.chas[j])): (1 if dl[j] else -1, float(baza[j])) for j in np.flatnonzero(dl | kr)}


def test_polosa_dlinnaya_izvestnyj_otvet():
    p = T.pravila("polosa_chas", T.blok_chas(), "S2")
    # окно часа 15:00 дня 1 — закрытия 10…14 этого дня: 100, 101, 100, 101, 100 (m = 100,4; σ = √0,3); 90 < m − 2σ; U = 90 + 0,5 · (100,4 − 90) = 95,2
    assert signaly([D0, dolgaya()], p) == {(1, 15): (1, pytest.approx(100.4))}
    x0, x1 = (T.sdelki(polosa_chas, [D0, dolgaya()], p, e) for e in (0, 1))
    assert [(a, round(float(b), 9), c, round(float(d), 9), s) for a, b, c, d, s in x0] == [(91, 90.0, 94, 95.2, 1)]      # бар 55 + 36 — последний бар часа 15:00; цель — бар 16:20
    assert [(a, round(float(b), 9), c, round(float(d), 9), s) for a, b, c, d, s in x1] == [(92, 90.0, 94, 95.2, 1)]      # открытие следующего бара (55 + 37)


def test_polosa_korotkaya_izvestnyj_otvet():
    d1 = T.den_chasov([100, 101, 100, 101, 100, 110, 110, 110, 110], izm={(6, 2): (110, 110, 104, 110)})
    p = T.pravila("polosa_chas", T.blok_chas(), "S2")
    assert signaly([D0, d1], p) == {(1, 15): (-1, pytest.approx(100.4))}
    x = T.sdelki(polosa_chas, [D0, d1], p, 0)
    assert [(a, round(float(b), 9), c, round(float(d), 9), s) for a, b, c, d, s in x] == [(91, 110.0, 94, 105.2, -1)]      # U = 110 − 0,5 · 9,6


def test_z_izvestnyj_otvet_pervyj_chas_dnya_k_otkrytiyu_i_okno_cherez_dni():
    d0 = T.den_chasov(ZIG, p0=100.0)
    d1 = T.den_chasov([97] + [97] * 8, p0=100.0, izm={(1, 0): (97, 98.6, 97, 97)})            # r(10:00 дня 1) = 97 / 100 − 1 = −0,03 (база — открытие дня)
    r = [100.0 / 100 - 1] + [ZIG[i] / ZIG[i - 1] - 1 for i in range(1, 9)]
    sd = statistics.stdev(r[4:9])                                                          # последние пять доходностей — часы 14…18 дня 0 (окно через ночь)
    assert -0.03 <= -2.0 * sd
    p = T.pravila("polosa_chas", T.blok_chas(sila="z"), "S1")
    assert signaly([d0, d1], p) == {(1, 10): (1, 100.0)}
    x0, x1 = (T.sdelki(polosa_chas, [d0, d1], p, e) for e in (0, 1))
    assert [(a, round(float(b), 9), c, round(float(d), 9), s) for a, b, c, d, s in x0] == [(61, 97.0, 62, 98.5, 1)]      # U = 97 + 0,5 · (100 − 97)
    assert [(a, round(float(b), 9), c, round(float(d), 9), s) for a, b, c, d, s in x1] == [(62, 97.0, 62, 98.5, 1)]      # цель — с бара входа


def test_z_vtoroj_chas_k_zakrytiyu_predyduschego_chasa():
    d1 = T.den_chasov([100, 96, 96, 96, 96, 96, 96, 96, 96], p0=100.0)                    # r(11:00) = 96 / 100 − 1 к закрытию часа 10:00
    p = T.pravila("polosa_chas", T.blok_chas(sila="z"), "S1")
    assert signaly([T.den_chasov(ZIG, p0=100.0), d1], p) == {(1, 11): (1, 100.0)}


def test_neполnyj_chas_signala_ne_daet_i_v_ryad_ne_vhodit():
    p = T.pravila("polosa_chas", T.blok_chas(), "S2")
    assert (1, 15) in signaly([D0, dolgaya()], p)
    assert (1, 15) not in signaly([D0, T.den_chasov([100, 101, 100, 101, 100, 90, 90, 90, 90], propusk=(910,))], p)      # нет бара 15:10 — час 15:00 неполный
    # неполный час 14:00 дня 0 выпадает из окна: окно часа 15:00 дня 0-го 5-го часа — четыре полных часа до него, окно из пяти закрытий кончается на 13:00
    d0 = T.den_chasov([100, 101, 100, 101, 100, 90, 90, 90, 90], propusk=(600 + 240 + 20,))      # 14:20 нет → часа 14 в ряду нет
    assert signaly([d0], p) == {}                                                                  # до часа 15:00 только четыре закрытия (10…13) — окна из пяти нет


def test_okno_ne_vklyuchaet_tekushchij_bar():
    p = T.pravila("polosa_chas", T.blok_chas(okno=5, kd=1.9), "S2")
    # окно из пяти закрытий до часа 15:00; с текущим баром (90) в окне σ была бы заметно больше и сигнала не было бы
    assert (1, 15) in signaly([D0, dolgaya()], p)


def test_vremya_signala_s_po_i_posledniy_bar_dnya():
    zakr = [100, 101, 100, 101, 100, 101, 100, 101, 100]
    dd = [D0, T.den_chasov(zakr[:7] + [90, 90])]                                              # провал в часе 17:00 (h = 7)
    assert signaly(dd, T.pravila("polosa_chas", T.blok_chas(po="16:00"), "S2")) == {}
    assert set(signaly(dd, T.pravila("polosa_chas", T.blok_chas(po="17:00"), "S2"))) == {(1, 17)}
    assert signaly(dd, T.pravila("polosa_chas", T.blok_chas(s="18:00", po="18:00"), "S2")) == {}      # час 18:00 заканчивается последним баром дня: следующего бара нет
    assert signaly(dd, T.pravila("polosa_chas", T.blok_chas(s="10:00", po="18:00"), "S2")).keys() == {(1, 17)}


@pytest.mark.parametrize("sila,kd,kk", [("polosa", 2.0, 2.0), ("polosa", 1.2, 2.5), ("z", 2.0, 2.0), ("z", 1.0, 2.5)])
@pytest.mark.parametrize("seed,propuski", [(1, 0.0), (2, 0.0), (3, 0.03), (4, 0.03), (5, 0.1)])
def test_sverka_s_nezavisimoj_formuloj_na_sluchajnyh_ryadah(sila, kd, kk, seed, propuski):
    dni = T.sluchajnye_dni(np.random.default_rng(seed), 25, propuski)
    p = T.pravila("polosa_chas", T.blok_chas(sila=sila, okno=12, kd=kd, kk=kk, po="18:00"), "S1" if sila == "z" else "S2")
    kod, et = signaly(dni, p), T.etalon_chas(dni, sila, 12, kd, kk, "10:00", "18:00")
    assert set(kod) == set(et) and all(kod[k][0] == et[k][0] and math.isclose(kod[k][1], et[k][1], rel_tol=1e-9) for k in kod)


def test_sverka_daet_signaly_na_sluchajnom_ryade():
    """Контроль: сверка не пустая (случайный ряд с порогом 1,0 даёт сигналы обеих сторон)."""
    dni = T.sluchajnye_dni(np.random.default_rng(11), 25)
    et = T.etalon_chas(dni, "polosa", 12, 1.0, 1.0, "10:00", "18:00")
    assert {v[0] for v in et.values()} == {1, -1} and len(et) > 10


def test_odna_poziciya_na_bumagu():
    # провал в 11:00 (цель не достигается до конца дня), второй провал в 14:00 при открытой позиции — второй сигнал не исполняется
    dd = [D0, T.den_chasov([100, 101, 100, 101, 100, 80, 60, 50, 50])]
    p = T.pravila("polosa_chas", T.blok_chas(cel=0.5, po="17:00"), "S2")
    sg = signaly(dd, p)
    assert len(sg) >= 2                                                                         # сигналов несколько
    x = T.sdelki(polosa_chas, dd, p, 0)
    assert len(x) == 1 and x[0][2] == 55 + 54                                                    # одна сделка, выход по закрытию дня (цели нет)


def test_napravleniya_dlinnye_ubirayut_korotkie():
    d1 = T.den_chasov([100, 101, 100, 101, 100, 110, 110, 110, 110])
    assert len(T.sdelki(polosa_chas, [D0, d1], T.pravila("polosa_chas", T.blok_chas(), "S2", "obe"), 0)) == 1
    assert T.sdelki(polosa_chas, [D0, d1], T.pravila("polosa_chas", T.blok_chas(), "S2", "dlinnye"), 0) == []


def ist2(dni_a, dni_b):
    return T.istochnik(None, None, {"AFLT": dni_a, "ALRS": dni_b})


def baru2(ist, p, e=0):
    n = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya").n
    return polosa_chas.baru(ist, "S2", p, (e,), ("AFLT", "ALRS"), K.COMM, 0, False, "osnovnaya", {t: (0, n) for t in ("AFLT", "ALRS")})


@pytest.mark.parametrize("maks,torguyut", [(1, 0), (2, 2), (None, 2)])
def test_maks_signalov_schitaet_bumagi_s_signalom_na_chasovom_bare(maks, torguyut):
    p = T.pravila("polosa_chas", T.blok_chas(maks=maks), "S2")
    x = baru2(ist2([D0, dolgaya()], [D0, dolgaya()]), p)
    assert sum(len(a[0]) for a in x[3][0].values()) == torguyut


def test_maks_signalov_signal_na_drugom_chase_ne_schitaetsya():
    d_drugoj = T.den_chasov([100, 101, 100, 101, 100, 101, 90, 90, 90])                   # провал на час позже (16:00)
    p = T.pravila("polosa_chas", T.blok_chas(maks=1), "S2")
    x = baru2(ist2([D0, dolgaya()], [D0, d_drugoj]), p)
    assert {t: len(a[0]) for t, a in x[3][0].items()} == {"AFLT": 1, "ALRS": 1}


def test_zapret_korotkih_v_den_zapreta_i_vne_ego():
    d1 = T.den_chasov([100, 101, 100, 101, 100, 110, 110, 110, 110])
    p = T.pravila("polosa_chas", T.blok_chas(zapret=True), "S2")
    assert T.sdelki(polosa_chas, [D0, d1], p, 0, start="2022-02-22") != [] and T.sdelki(polosa_chas, [D0, d1], p, 0, start="2022-02-23") == []      # день 1 = 23.02 — вне запрета, 24.02 — в запрете
    dl = [D0, dolgaya()]
    assert T.sdelki(polosa_chas, dl, p, 0, start="2022-02-23") != []                          # длинные в запрет не попадают


def test_pozicii_i_komissiya_v_raschete():
    ist = T.istochnik([D0, dolgaya()])
    p = T.pravila("polosa_chas", T.blok_chas(), "S2")
    n = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya").n
    pos, gro, kom, sdel = polosa_chas.baru(ist, "S2", p, (0,), ("AFLT",), K.COMM, 0, False, "osnovnaya", {"AFLT": (0, n)})
    a = sdel[0]["AFLT"][0]
    assert a.shape == (1, 4) and a[0, 1] == 1.0 and math.isclose(a[0, 2], math.log(95.2 / 90.0), rel_tol=1e-9) and math.isclose(a[0, 3], 2 * K.COMM)
    assert np.flatnonzero(pos[0]["AFLT"]).tolist() == [91, 92, 93] and math.isclose(float(gro[0]["AFLT"].sum()), math.log(95.2 / 90.0), rel_tol=1e-9)


def test_pustaya_lenta_i_odin_den_ne_daut_signalov():
    p = T.pravila("polosa_chas", T.blok_chas(), "S2")
    assert signaly([D0], p) == {} and T.sdelki(polosa_chas, [D0], p, 0) == []
