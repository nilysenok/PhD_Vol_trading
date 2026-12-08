"""K48, `razryv_otkr.porog_storon` и `razryv_otkr.filtr_dlinnyh`: порог по стороне сделки; фильтр покупок по тренду индекса (`rynok`) или бумаги (`trend`), продажи без фильтра, день D в среднюю не входит."""
import math
from dataclasses import replace

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k42 as T42
import kontr_pr_k47 as T7
import kontr_pr_k48 as T
from moex_volatility.kontr.pravila import razryv_otkr, signaly, storony, vnutridnevnye as vn

G = 0.05
R = [math.log(b / a) for a, b in zip(K.ISTORIYA[:-1], K.ISTORIYA[1:])]       # доходности дней 1…5 (окно σ при D = 6, okno = 5)
SIGMA = float(np.std(R, ddof=1))
Z = G / SIGMA                                                                # |z| разрыва ±G (вниз и вверх — одинаковый по модулю)
VVERH, VNIZ = 101.0 * math.exp(G), 101.0 * math.exp(-G)


def sd(O, ps=None, **kw):
    """Сделки дня D (плоский день с открытием и закрытием O) при `porog_storon` ps = (длинные, короткие) и общем `porog` 1,5."""
    p = T.S1(porog_storon=None if ps is None else {"dlinnye": ps[0], "korotkie": ps[1]}, **kw)
    return T.sdelki(K.istochnik(T.dni_zakr(K.ISTORIYA, T.den(O))), p)


def test_odin_i_tot_zhe_razryv_po_modulyu_daet_signal_na_odnoj_storone_i_ne_daet_na_drugoj():
    assert Z > 1.5 and sd(VVERH)[0][4] == -1 and sd(VNIZ)[0][4] == 1             # контроль: общий порог 1,5 — обе стороны
    assert [x[4] for x in sd(VVERH, (Z + 0.1, Z - 0.1))] == [-1] and sd(VNIZ, (Z + 0.1, Z - 0.1)) == []
    assert sd(VVERH, (Z - 0.1, Z + 0.1)) == [] and [x[4] for x in sd(VNIZ, (Z - 0.1, Z + 0.1))] == [1]
    assert sd(VVERH, (Z + 0.1, Z + 0.1)) == [] and sd(VNIZ, (Z + 0.1, Z + 0.1)) == []


@pytest.mark.parametrize("a,b", [(1.5, 1.5), (2.0, 2.0), (Z + 0.1, Z + 0.1)])
def test_ravnye_porogi_storon_dayut_obychnyj_porog(a, b):
    for O in (VVERH, VNIZ, 99.0, 103.0):
        assert sd(O, (a, b)) == T.sdelki(K.istochnik(T.dni_zakr(K.ISTORIYA, T.den(O))), T.S1(porog=a))


def test_porog_blok_ne_ispolzuetsya_pri_porog_storon():
    assert sd(VVERH, (Z - 0.1, Z - 0.1), porog=50.0) == sd(VVERH, (Z - 0.1, Z - 0.1), porog=0.1) != []


def test_maks_signalov_schitaet_po_porogam_storon():
    p = lambda ps: T.S1(porog_storon={"dlinnye": ps[0], "korotkie": ps[1]})
    ist = lambda O: K.istochnik(T.dni_zakr(K.ISTORIYA, T.den(O)))
    n = lambda O, ps: sum(razryv_otkr.chislo_signalov(ist(O), p(ps), False, "osnovnaya", None).values())
    assert n(VVERH, (Z + 0.1, Z - 0.1)) == 1 and n(VNIZ, (Z + 0.1, Z - 0.1)) == 0 and n(VVERH, (Z - 0.1, Z + 0.1)) == 0 and n(VNIZ, (Z - 0.1, Z + 0.1)) == 1


def test_porog_storon_s_ili_zamenyaet_porog_obeih_uslovij():
    """Основное `z` и `ili` `polosa_doh` (день с историей K42): результат = объединение условий при пороге своей стороны (независимо от `porog` блока)."""
    ili = {"sila": "polosa_doh", "okno": 5, "porog": 9.0}
    bol = []
    for o in np.linspace(80.0, 140.0, 61):
        vh = K.istochnik(T42.dni_doh(float(o))).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
        d = vn.Dni(vh)
        r = T.S1(porog=9.0, ili=ili, porog_storon={"dlinnye": 1.0, "korotkie": 2.0}).razryv_otkr
        a = razryv_otkr.signal(vh, d, r)
        ref = (razryv_otkr.signal(vh, d, replace(r, porog_storon=None, porog=1.0, ili=replace(r.ili, porog=1.0)))[0],
               razryv_otkr.signal(vh, d, replace(r, porog_storon=None, porog=2.0, ili=replace(r.ili, porog=2.0)))[1])
        assert all(list(x) == list(y) for x, y in zip(a, ref))
        bol.append((bool(a[0][-1]), bool(a[1][-1])))
    assert any(x for x, _ in bol) and any(y for _, y in bol)


# ---------- filtr_dlinnyh ----------
H_VYSHE = K.ISTORIYA                                  # C(D−1) = 101 выше средней дней 1…5 (100,6)
H_NIZHE = (100.0, 101.0, 100.0, 101.0, 100.0, 99.5)   # C(D−1) = 99,5 ниже средней (100,3)
H_RAVNO = (95.0, 100.0, 100.0, 100.0, 100.0, 100.0)   # C(D−1) = 100 = средняя дней 1…5


def trend(zakr, den, vid="trend", okno=5, ind=None, e=0, vn_mod=vn):
    ist = K.istochnik(T.dni_zakr(zakr, den), ind=ind)
    return T.sdelki(ist, T.S1(filtr_dlinnyh={"vid": vid, "okno": okno}), e, vn_mod=vn_mod)


def test_trend_pokupka_tolko_pri_zakrytii_vyshe_srednej_prodazha_bez_filtra():
    assert len(trend(H_VYSHE, T7.dl())) == 1
    assert trend(H_NIZHE, T7.dl()) == []                                       # покупка запрещена
    assert [x[4] for x in trend(H_NIZHE, T7.kr())] == [-1]                     # продажа не фильтруется
    assert trend(H_RAVNO, T7.dl()) == []                                       # строго выше


def test_trend_den_D_v_srednyuyu_ne_vhodit():
    assert len(trend(H_VYSHE, T7.dl(b11=(95.2, 131.0, 95.1, 130.0)))) == 1     # закрытие дня D = 130 не повышает среднюю
    assert len(trend(H_VYSHE, T7.dl(b11=(95.2, 95.4, 80.0, 80.0)))) == 1


def test_trend_oba_ispolneniya_i_net_okna():
    assert len(trend(H_VYSHE, T7.dl(), e=1)) == 1 and trend(H_NIZHE, T7.dl(), e=1) == []
    assert len(trend(H_VYSHE, T7.dl(), okno=6)) == 1                           # ровно 6 дней истории — окно есть
    assert trend(H_VYSHE, T7.dl(), okno=7) == []                               # окна из 7 закрытий (D−7 … D−1) нет — покупки нет


def test_trend_okno_chitaetsya_po_D_minus_okno_do_D_minus_1_perebor():
    for zerno in range(6):
        rng = np.random.default_rng(zerno)
        dni = T.sluchajnye_dni(rng, 30)
        vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
        d = vn.Dni(vh)
        for okno in (5, 7, 12):
            r = T.S1(filtr_dlinnyh={"vid": "trend", "okno": okno})
            m = storony.filtr(K.istochnik(dni), vh, r, "osnovnaya")
            ref = np.array([k >= okno and d.cl[k - 1] > sum(d.cl[k - okno:k]) / okno for k in range(d.n)])
            assert list(m[d.nach]) == list(ref) and m.shape == (vh.n,)


IND_VYSHE = [1000.0] * 5 + [1010.0, 1010.0]                    # индекс: закрытие D−1 = 1010 выше средней дней 1…5 (1002)
IND_NIZHE = [1000.0, 1010.0, 1010.0, 1010.0, 1010.0, 1000.0, 1000.0]


def rynok(ind, den, **kw):
    return trend(K.ISTORIYA, den, vid="rynok", ind=K.indeks_df(7, close=ind), **kw)


def test_rynok_pokupka_tolko_pri_indekse_vyshe_srednej():
    assert len(rynok(IND_VYSHE, T7.dl())) == 1
    assert rynok(IND_NIZHE, T7.dl()) == []
    assert [x[4] for x in rynok(IND_NIZHE, T7.kr())] == [-1]


def test_rynok_den_D_indeksa_ne_vhodit():
    assert len(rynok(IND_VYSHE[:-1] + [5000.0], T7.dl())) == 1
    assert rynok(IND_NIZHE[:-1] + [5000.0], T7.dl()) == []


def test_rynok_tot_zhe_ryad_chto_u_rynok_dnevnyh_variantov_perebor():
    for zerno in range(4):
        rng = np.random.default_rng(10 + zerno)
        dni = T.sluchajnye_dni(rng, 25)
        close = list(1000.0 + np.cumsum(rng.normal(0, 5, 25)))
        ist = K.istochnik(dni, ind=K.indeks_df(25, close=close))
        vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
        d = vn.Dni(vh)
        for okno in (5, 10):
            m = storony.filtr(ist, vh, T.S1(filtr_dlinnyh={"vid": "rynok", "okno": okno}), "osnovnaya")
            ref = np.array([k >= okno and close[k - 1] > sum(close[k - okno:k]) / okno for k in range(d.n)])
            assert list(m[d.nach]) == list(ref)
            dnev = signaly._fil_rynok(ist, vh, type("P", (), {"rynok": type("R", (), {"rezhim": "vyshe", "tf": "1d", "okno": okno})(), "sessii": "osnovnaya"})(), "osnovnaya")
            assert list(m) == list(dnev)
