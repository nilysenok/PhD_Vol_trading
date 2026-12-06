"""K25, G5: честность `rang` по построению. Порча баров строго после дня отбора D = L(W) — у любой бумаги, у всех, у индекса, цен и объёма, с дивидендами и без, с
фильтрами рынка / объёма / режима волатильности / тренда — не меняет ни состав недель до W включительно, ни позиции, доход и комиссию на барах до D включительно (e = 0
и e = 1: при e = 1 исполнение по открытию бара D + 1 в отбор не входит, поэтому бары ≤ D равны). Контроль значимости: порча баров ≤ D меняет состав. Мутант «оценка включает
бар после L(W)» ловится тем же тестом."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k25 as K
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import rang_schet, signaly

N = 500
NED_D = 40                                         # D — день отбора недели с номером 41 по порядку закрытых недель
FIL = {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 20}, "obem": {"min_obem": {"okno": 5, "doli": 0.3}}, "dop": {"rezhim_vol_max": 3.0},
       "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 10}}


def sobytiya():
    daty = pd.bdate_range("2015-01-05", periods=N)
    return {t: [(np.datetime64(daty[i], "D"), 1.0) for i in (60, 120, 205, 260, 300)] for t in ("AFLT", "SBER", "LKOH")}


def ryady():
    return S.bary_1d(N, 3, start="2015-01-05"), S.indeks_1d(N, start="2015-01-05")


def isporcheno(bary, ind, nachalo, konec, kto, seed=0):
    """Копии рядов; бары с датой в (nachalo, konec] у `kto` ('vse' | тикер | 'indeks') заменены случайными ценами и объёмом."""
    r = np.random.default_rng(seed)
    b2, i2 = {t: d.copy() for t, d in bary.items()}, ind.copy()
    for imya, x in list(b2.items()) + [("indeks", i2)]:
        if kto not in ("vse", imya):
            continue
        m = ((x["datetime"] > nachalo) & (x["datetime"] <= konec)).values
        for k in ("open", "high", "low", "close"):
            x.loc[m, k] = x.loc[m, k].values * r.uniform(0.4, 2.5, m.sum())
        x.loc[m, "volume"] = x.loc[m, "volume"].values * r.uniform(0.1, 5, m.sum())
    return b2, i2


def raschet(bary, ind, div, modul=rang_schet, sid="S1"):
    ist = signaly.Istochnik(lambda tf: bary, lambda tf: ind, sobytiya())
    p = K.pravila(sid, rang=K.rang_d(sid, okno=2, n=4, sila_okno=20), **FIL)
    sost = modul.sostav(ist, sid, p, S.BUMAGI, div, "fajl")
    pos, gro, kom, _ = modul.baru(ist, sid, p, (0, 1), S.BUMAGI, K.COMM, 0, div, "fajl", {t: (0, N) for t in S.BUMAGI})
    return sost, (pos, gro, kom), ist


def dni_bumag(bary):
    return {t: pd.DatetimeIndex(bary[t]["datetime"]).values.astype("datetime64[ns]").astype(np.int64) // rang_schet.SUTKI for t in S.BUMAGI}


def sravnit(a, b, D, daty):
    """Состав недель с L ≤ D и массивы по барам ≤ D равны."""
    (sa, (pa, ga, ka), _), (sb, (pb, gb, kb), _) = a, b
    nedeli = [i for i, (L, _, _) in enumerate(sa) if L <= D]
    sostav_ravny = all(sorted(sa[i][2]) == sorted(sb[i][2]) for i in nedeli)
    poz = True
    for e in (0, 1):
        for t in S.BUMAGI:
            kD = int(np.searchsorted(daty[t], D, side="right"))            # число баров ≤ D
            poz &= (np.array_equal(pa[e][t][:kD], pb[e][t][:kD]) and np.allclose(ga[e][t][:kD], gb[e][t][:kD], atol=1e-12)
                    and np.allclose(ka[e][t][:kD], kb[e][t][:kD], atol=1e-15))
    return sostav_ravny, poz, len(nedeli)


@pytest.mark.parametrize("div", [False, True])
@pytest.mark.parametrize("kto", ["vse", "indeks", "LKOH", "SBER", "AFLT"])
def test_porcha_posle_D_ne_menyaet_do_D(kto, div):
    bary, ind = ryady()
    Ld = rang_schet.zakrytye_nedeli(signaly.Istochnik(lambda tf: bary, lambda tf: ind), K.pravila("S1", **FIL), "fajl")[NED_D]
    D = pd.Timestamp(Ld * rang_schet.SUTKI)
    daty = dni_bumag(bary)
    b2, i2 = isporcheno(bary, ind, D, pd.Timestamp("2100-01-01"), kto)
    a, b = raschet(bary, ind, div), raschet(b2, i2, div)
    sost_ok, poz_ok, n = sravnit(a, b, Ld, daty)
    assert n >= NED_D and sost_ok and poz_ok
    assert any(len(x[2]) > 0 for x in a[0][:NED_D])                          # контроль: до D что-то покупалось


def test_kontrol_znachimosti_porcha_do_D_menyaet():
    """Тест способен упасть: порча баров за 30 дней ДО D (включая D) у всех меняет состав и позиции."""
    bary, ind = ryady()
    Ld = rang_schet.zakrytye_nedeli(signaly.Istochnik(lambda tf: bary, lambda tf: ind), K.pravila("S1", **FIL), "fajl")[NED_D]
    D = pd.Timestamp(Ld * rang_schet.SUTKI)
    daty = dni_bumag(bary)
    b2, i2 = isporcheno(bary, ind, D - pd.Timedelta(days=30), D, "vse")
    sost_ok, poz_ok, _ = sravnit(raschet(bary, ind, False), raschet(b2, i2, False), Ld, daty)
    assert not (sost_ok and poz_ok)


def test_mutant_bar_posle_L_W_lovitsya_porchej_budushchego(monkeypatch):
    bary, ind = ryady()
    Ld = rang_schet.zakrytye_nedeli(signaly.Istochnik(lambda tf: bary, lambda tf: ind), K.pravila("S1", **FIL), "fajl")[NED_D]
    D = pd.Timestamp(Ld * rang_schet.SUTKI)
    daty = dni_bumag(bary)
    rs, _ = K.s_mutantom("bar_posle", monkeypatch)
    b2, i2 = isporcheno(bary, ind, D, pd.Timestamp("2100-01-01"), "vse")
    sost_ok, poz_ok, _ = sravnit(raschet(bary, ind, False, rs), raschet(b2, i2, False, rs), Ld, daty)
    assert not (sost_ok and poz_ok)


def test_polosa_tozhe_chestnaya():
    bary, ind = ryady()
    Ld = rang_schet.zakrytye_nedeli(signaly.Istochnik(lambda tf: bary, lambda tf: ind), K.pravila("S2", **FIL), "fajl")[NED_D]
    D = pd.Timestamp(Ld * rang_schet.SUTKI)
    daty = dni_bumag(bary)
    b2, i2 = isporcheno(bary, ind, D, pd.Timestamp("2100-01-01"), "vse", seed=2)
    sost_ok, poz_ok, _ = sravnit(raschet(bary, ind, False, sid="S2"), raschet(b2, i2, False, sid="S2"), Ld, daty)
    assert sost_ok and poz_ok
