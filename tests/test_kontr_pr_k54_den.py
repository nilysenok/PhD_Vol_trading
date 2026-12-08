"""K54: блок `polosa_den` — известные ответы на руках (polosa и z, обе стороны, оба исполнения, выход по средней / цели / сроку), сверка с независимой формулой на случайных рядах, окно без дня D,
одна позиция, `maks_signalov`, `zapret_korotkih` по дню входа, дивиденды внутри удержания, конец ряда. Сети и настоящих данных нет. День — 12 плоских баров (индекс первого бара дня k — 12·k)."""
import math
import statistics

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k54 as T
from moex_volatility.kontr.pravila import polosa_den, vnutridnevnye as vn

ISTORIYA = [100, 101, 100, 101, 100, 101]
DL = ISTORIYA + [90, 95, 96, 97, 97, 97]                       # S2: D = 6 (90 < m − 2σ, m = 100,6); выход по средней — день 9
KR = ISTORIYA + [112, 107, 106, 105, 105, 105]
PROVAL_98 = ISTORIYA + [90, 98.2, 95, 95, 95, 95]               # день 7 различает среднюю выхода без дня и с днём
Z = [100, 101, 100, 101, 100, 101, 100, 101, 100, 94, 95, 97, 97, 97, 97]      # S1: D = 9 (R3 = −0,06)


def ist(closes, start="2015-01-05", tikery=None):
    return K.istochnik([K.pl(c) for c in closes], None, None, start) if tikery is None else None


def sd(closes, p, e=0, start="2015-01-05", chislo=None, sob=None, dop=None):
    vh = K.istochnik([K.pl(c) for c in closes], sob, None, start).ryad("10m", "osnovnaya", "AFLT", sob is not None, "osnovnaya")
    return polosa_den.sdelki(vh, vn.Dni(vh), dop or (np.ones(vh.n, dtype=bool),) * 2, p, e, 0, chislo)


def kr(x):
    return [(a, round(float(b), 9), c, round(float(d), 9), s) for a, b, c, d, s in x]


def P(sila="polosa", sid="S2", napravleniya="obe", **kw):
    return T.pravila("polosa_den", T.blok_den(sila=sila, **kw), sid, napravleniya)


def test_polosa_dlinnaya_vyhod_po_srednej():
    assert kr(sd(DL, P(), 0)) == [(83, 90.0, 119, 97.0, 1)]      # вход по закрытию дня 6 (бар 83); m(9) = 96,4 ≤ C(9) = 97 — выход по закрытию дня 9 (бар 119)
    assert kr(sd(DL, P(), 1)) == [(84, 95.0, 119, 97.0, 1)]      # вход по открытию дня 7 (бар 84)


def test_polosa_korotkaya_vyhod_po_srednej():
    assert kr(sd(KR, P(), 0)) == [(83, 112.0, 119, 105.0, -1)]   # m(9) = 105,2 ≥ C(9) = 105
    assert kr(sd(KR, P(), 1)) == [(84, 107.0, 119, 105.0, -1)]


def test_srok_dnej_vyhod_na_zakrytii_dnya_D_plus_dnej():
    assert kr(sd(DL, P(dnej=2), 0)) == [(83, 90.0, 107, 96.0, 1)]    # средняя не пересечена до дня 8 = D + 2: выход по закрытию дня 8
    assert kr(sd(DL, P(dnej=3), 0)) == [(83, 90.0, 119, 97.0, 1)]    # день 9 = D + 3: пересечение и срок в один день


def test_srok_za_koncom_ryada_poslednij_den():
    cl = ISTORIYA + [90, 95, 96]                                     # дней после D всего два; dnej = 5 — выход по закрытию последнего дня (8)
    assert kr(sd(cl, P(dnej=5), 0)) == [(83, 90.0, 107, 96.0, 1)]


def test_poslednij_den_ryada_bez_sdelki():
    assert sd(ISTORIYA + [90], P(), 0) == [] and sd(ISTORIYA + [90], P(), 1) == []      # у D нет следующего дня


def test_z_vyhod_po_celi_i_srok():
    r = [Z[i] / Z[i - 1] - 1 for i in range(1, 9)]
    s = statistics.stdev(r[1:6])                                     # доходности дней 2…6 — до D − 3 = 6 включительно
    assert -0.06 <= -2.0 * s * math.sqrt(3.0)
    p = P("z", "S1", cel=0.5)
    assert kr(sd(Z, p, 0)) == [(119, 94.0, 143, 97.0, 1)]            # вход по закрытию дня 9 (бар 119); доходность 97 / 94 − 1 = 3,2 % ≥ 0,5 · 6 % — выход по закрытию дня 11 (бар 143)
    assert kr(sd(Z, p, 1)) == [(120, 95.0, 179, 97.0, 1)]            # от входа 95 цель 3 % — 97,85 не достигнута: срок D + 5 = день 14 (бар 179)


@pytest.mark.parametrize("sila,sid", [("polosa", "S2"), ("z", "S1")])
@pytest.mark.parametrize("kd,kk", [(2.0, 2.0), (1.0, 2.5), (1.5, 0.8)])
@pytest.mark.parametrize("seed", range(6))
def test_sverka_s_nezavisimoj_formuloj_na_sluchajnyh_ryadah(sila, sid, kd, kk, seed):
    rng = np.random.default_rng(seed)
    cl = list(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 60))))
    vh = K.istochnik([K.pl(c) for c in cl]).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    dl, kr_, r3 = polosa_den.signal(vh, vn.Dni(vh), P(sila, sid, okno=8, kd=kd, kk=kk, cel=0.5 if sila == "z" else None).polosa_den)
    et = T.etalon_den(cl, sila, 8, kd, kk)
    assert {k: 1 for k in np.flatnonzero(dl)} | {k: -1 for k in np.flatnonzero(kr_)} == {k: v[0] for k, v in et.items()}


def test_sverka_dayot_signaly_na_sluchajnom_ryade():
    """Контроль: сверка не пустая (оба знака у обеих сил)."""
    cl = list(100.0 * np.exp(np.cumsum(np.random.default_rng(5).normal(0.0, 0.01, 200))))
    for sila in ("polosa", "z"):
        assert {v[0] for v in T.etalon_den(cl, sila, 8, 1.0, 1.0).values()} == {1, -1}


def test_okno_polosy_ne_vklyuchaet_den_D():
    # окно из пяти закрытий до D − 1: 101, 100, 101, 100, 101. С днём D (90) в окне σ была бы ≈ 4,4 и сигнала не было бы
    p = P(okno=5, kd=2.0).polosa_den
    vh = K.istochnik([K.pl(c) for c in DL]).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    assert np.flatnonzero(polosa_den.signal(vh, vn.Dni(vh), p)[0]).tolist()[:1] == [6]


def test_srednyaya_vyhoda_ne_vklyuchaet_tekushchij_den():
    # день 7: C = 98,2; средняя без дня 7 — 98,4 (выхода нет), с днём 7 была бы 98,04 (выход); дальше закрытия 95 — выход по сроку, день 11
    assert kr(sd(PROVAL_98, P(), 0)) == [(83, 90.0, 12 * 11 + 11, 95.0, 1)]


def test_odna_poziciya_na_bumagu():
    cl = ISTORIYA + [90, 80, 70, 60, 50, 50, 50]                      # сигналы падают каждый день, средняя недостижима; позиция держится до D + 5 = день 11
    assert kr(sd(cl, P(), 0)) == [(83, 90.0, 12 * 11 + 11, 50.0, 1)]                                   # одна сделка: сигналы дней 7…11 при открытой позиции не исполняются
    x = kr(sd(cl, P(dnej=1), 0))                                                                       # контроль: при сроке 1 день позиция закрывается, и сигнал дня 8 исполняется
    assert len(x) >= 2 and x[1][0] > x[0][2] - 12 and x[0][2] == 12 * 7 + 11


def test_napravleniya_dlinnye_ubirayut_korotkie():
    assert kr(sd(KR, P(napravleniya="dlinnye"), 0)) == [] and len(sd(KR, P(napravleniya="obe"), 0)) == 1


def sd2(c1, c2, p, e=0, **kw):
    ist_ = K.istochnik([K.pl(c) for c in c1], None, None)
    import kontr_pr_k54 as T_
    ist_ = T_.signaly.Istochnik(lambda tf: {"AFLT": K.df_iz([K.pl(c) for c in c1]), "ALRS": K.df_iz([K.pl(c) for c in c2])}, lambda tf: K.indeks_df(len(c1)), None)
    n = ist_.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya").n
    return polosa_den.baru(ist_, "S2", p, (e,), ("AFLT", "ALRS"), K.COMM, 0, False, "osnovnaya", {t: (0, n) for t in ("AFLT", "ALRS")})


@pytest.mark.parametrize("maks,torguyut", [(1, 0), (2, 2), (None, 2)])
def test_maks_signalov_schitaet_bumagi_s_signalom_v_den_D(maks, torguyut):
    x = sd2(DL, DL, P(maks=maks))
    assert sum(len(a[0]) for a in x[3][0].values()) == torguyut


def test_maks_signalov_signal_v_drugoj_den_ne_schitaetsya():
    c2 = ISTORIYA + [101, 90, 95, 96, 97, 97]                          # ALRS: провал на день позже
    x = sd2(DL, c2, P(maks=1))
    assert {t: len(a[0]) for t, a in x[3][0].items()} == {"AFLT": 1, "ALRS": 1}


def test_zapret_korotkih_po_dnyu_vhoda():
    p = P(zapret=True)
    # D = 23.02.2022 (вне запрета), D + 1 = 24.02.2022 (запрет): «закрытие t» входит в день D, «следующий бар» — в день D + 1
    cl = KR
    assert len(sd(cl, p, 0, start="2022-02-15")) == 1 and sd(cl, p, 1, start="2022-02-15") == []
    assert sd(cl, p, 0, start="2022-02-24") == [] and sd(cl, p, 1, start="2022-02-24") == []             # оба дня внутри периода
    assert len(sd(DL, p, 1, start="2022-02-24")) == 1                                                   # длинные в запрет не попадают


def test_dividendy_vnutri_uderzhaniya_odin_raz():
    sob = K.vyplaty((7, 3.0))                                          # отсечка в день 7: позиция, открытая по закрытию дня 6, дивиденд получает
    ist_ = K.istochnik([K.pl(c) for c in DL], sob)
    vh = ist_.ryad("10m", "osnovnaya", "AFLT", True, "osnovnaya")
    n = vh.n
    pos, gro, kom, tr = polosa_den.baru(ist_, "S2", P(), (0,), ("AFLT",), K.COMM, 0, True, "osnovnaya", {"AFLT": (0, n)})
    a = tr[0]["AFLT"][0]
    ie, pe, ix, px, s = polosa_den.sdelki(vh, vn.Dni(vh), (np.ones(n, dtype=bool),) * 2, P(), 0, 0)[0]
    ozhid = s * (math.log(px / pe) + sum(vh.dv[ie + 1:ix + 1]))        # дивиденд — один раз, в день отсечки внутри удержания (независимая формула: log-доходность по цепочке закрытий)
    assert vh.dv is not None and float(vh.dv[ie + 1:ix + 1].sum()) != 0.0 and float(vh.dv[:ie + 1].sum()) == 0.0
    assert math.isclose(a[0, 2], ozhid, rel_tol=1e-9) and math.isclose(float(gro[0]["AFLT"].sum()), ozhid, rel_tol=1e-9)


def test_pustaya_lenta_bez_signalov():
    assert sd(ISTORIYA, P(), 0) == [] and sd(ISTORIYA[:2], P(), 1) == []
