"""G1 (отбор бумаг и параметров): N сильнейших, отбор по прибыльности на окне, режимы параметров (постоянные / одни на все / свои), окно по прошлому."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import otbor_bumag as ob, pokazateli_schet as ps, variant


def _fr(dni, serii):
    """fr[(тикер, ci)] = (дни, net) из словаря {(тикер, ci): список net}."""
    d = np.array(dni, dtype="datetime64[D]")
    return {k: (d, np.asarray(v, float)) for k, v in serii.items()}


DNI = ["2017-03-01", "2017-09-01", "2018-03-01", "2018-09-01", "2019-03-01", "2019-09-01"]


def test_okno_do_konca_goda_Y_minus_1():
    a, b = ob.okno(2019, 2)
    assert (a, b) == (pd.Timestamp("2017-01-01"), pd.Timestamp("2018-12-31"))
    a, b = ob.okno(2017, 2, pd.Timestamp("2015-03-27"))
    assert (a, b) == (pd.Timestamp("2015-03-27"), pd.Timestamp("2016-12-31"))     # нижняя граница — начало разработки
    assert ob.okno(2022, 3)[1] == pd.Timestamp("2021-12-31")                       # ни одного дня года Y


def test_maska_n_sil_samye_silnye_v_odin_moment():
    t = np.array([1, 2, 3, 4], dtype=np.int64)
    sg = [np.array([1, 1, 0, 1], np.int8), np.array([1, 1, 1, 1], np.int8), np.array([1, 0, 1, 1], np.int8)]
    sl = [np.array([1.0, 5.0, 9.0, 2.0]), np.array([3.0, 4.0, 1.0, 2.0]), np.array([2.0, 9.0, 7.0, 2.0])]
    m = ob.maska_n_sil([t, t, t], sg, sl, [(0, 4)] * 3, 2)
    # момент 1: силы 1,3,2 → B, C; момент 2: у C нет сигнала, 5 и 4 → A, B; момент 3: у A нет сигнала, 1 и 7 → B, C;
    # момент 4: силы равны (2,2,2) → две первые бумаги списка A, B
    assert [list(x) for x in m] == [[False, True, False, True], [True, True, True, True], [True, False, True, False]]
    m1 = ob.maska_n_sil([t, t, t], sg, sl, [(0, 4)] * 3, 1)
    assert [x[0] for x in m1] == [False, True, False] and [x[2] for x in m1] == [False, False, True] and [x[3] for x in m1] == [True, False, False]


def test_maska_n_sil_raznye_momenty_ne_sorevnuyutsya_i_diapazon():
    t1, t2 = np.array([1, 2, 3], dtype=np.int64), np.array([10, 20, 30], dtype=np.int64)
    sg = [np.ones(3, np.int8), np.ones(3, np.int8)]
    sl = [np.array([1.0, 1.0, 1.0]), np.array([9.0, 9.0, 9.0])]
    m = ob.maska_n_sil([t1, t2], sg, sl, [(0, 3), (0, 3)], 1)
    assert m[0].all() and m[1].all()                                   # в разные моменты бары не конкурируют
    m = ob.maska_n_sil([t1, t1], sg, sl, [(0, 3), (1, 2)], 1)           # у второй бумаги в диапазоне только бар 1
    assert list(m[1][1:2]) == [True] and list(m[0]) == [True, False, True]
    assert all(x.all() for x in ob.maska_n_sil([t1, t1], sg, sl, [(0, 3)] * 2, None))


def test_vybor_postoyannye_pribylnost_strogo_bolshe():
    fr = _fr(DNI, {("A", 0): [0.1, 0.1, 0, 0, 0, 0], ("B", 0): [-0.1, 0.05, 0, 0, 0, 0], ("C", 0): [0.1, -0.1, 0, 0, 0, 0]})
    q = variant.Parametry()
    kb = ob.vybor_goda(fr, ("A", "B", "C"), 1, q, variant.Otbor(pribylnost=variant.Pribylnost(okno_let=2, min_summa=0.0)), 2019)
    # окно 2017–2018: A сумма 0,2; B −0,05; C ровно 0 (не строго больше) → торгует только A
    assert kb == {"A": 0, "B": None, "C": None}
    kb = ob.vybor_goda(fr, ("A", "B", "C"), 1, q, variant.Otbor(pribylnost=variant.Pribylnost(okno_let=2, min_summa=0.1)), 2019)
    assert kb == {"A": 0, "B": None, "C": None}
    kb = ob.vybor_goda(fr, ("A", "B", "C"), 1, q, variant.Otbor(pribylnost=variant.Pribylnost(okno_let=2, min_summa=0.25)), 2019)
    assert kb == {"A": None, "B": None, "C": None}
    assert ob.vybor_goda(fr, ("A", "B", "C"), 1, q, variant.Otbor(), 2019) == {"A": 0, "B": 0, "C": 0}


def test_vybor_svoi_i_odni_na_vse_i_kriterii():
    # комбинация 0: A хорош в 2017–2018, комбинация 1: хорош B; в 2019 всё наоборот — выбор для 2019 смотрит только на 2017–2018
    fr = _fr(DNI, {("A", 0): [0.3, 0.0, 0.3, 0, -9, -9], ("A", 1): [-0.1, 0.0, -0.1, 0, 9, 9],
                   ("B", 0): [-0.1, 0.0, -0.1, 0, 9, 9], ("B", 1): [0.2, 0.0, 0.2, 0, -9, -9]})
    svoi = variant.Parametry(rezhim="svoi", setka={"vhod.okno": [10, 20]}, kriterij="summa", okno_let=2)
    assert ob.vybor_goda(fr, ("A", "B"), 2, svoi, variant.Otbor(), 2019) == {"A": 0, "B": 1}
    odni = variant.Parametry(rezhim="odni_na_vse", setka={"vhod.okno": [10, 20]}, kriterij="summa", okno_let=2)
    assert ob.vybor_goda(fr, ("A", "B"), 2, odni, variant.Otbor(), 2019) == {"A": 0, "B": 0}      # среднее по бумагам: 0,2 против 0,1
    # окно 1 год: для 2019 смотрим только 2018 — тот же ответ; для 2018 — только 2017
    assert ob.vybor_goda(fr, ("A", "B"), 2, variant.Parametry(rezhim="svoi", setka={"vhod.okno": [10, 20]}, kriterij="summa", okno_let=1),
                         variant.Otbor(), 2018) == {"A": 0, "B": 1}
    # критерий Шарп: ряд с меньшей суммой, но стабильный, выигрывает у ряда с большой суммой и большим разбросом
    dni = ["2018-01-02", "2018-01-03", "2018-01-04", "2018-01-05"]
    fr2 = _fr(dni, {("A", 0): [0.01, 0.01, 0.011, 0.01], ("A", 1): [0.1, -0.05, 0.1, -0.05]})
    sh = variant.Parametry(rezhim="svoi", setka={"vhod.okno": [10, 20]}, kriterij="sharpe", okno_let=1)
    sm = variant.Parametry(rezhim="svoi", setka={"vhod.okno": [10, 20]}, kriterij="summa", okno_let=1)
    assert ob.vybor_goda(fr2, ("A",), 2, sh, variant.Otbor(), 2019) == {"A": 0}
    assert ob.vybor_goda(fr2, ("A",), 2, sm, variant.Otbor(), 2019) == {"A": 1}


def test_vybor_pustoe_okno_pervaya_kombinaciya():
    fr = _fr(DNI, {("A", 0): [0, 0, 0, 0, 0, 0], ("A", 1): [0, 0, 0, 0, 0, 0]})
    q = variant.Parametry(rezhim="svoi", setka={"vhod.okno": [10, 20]}, kriterij="summa", okno_let=1)
    assert ob.vybor_goda(fr, ("A",), 2, q, variant.Otbor(), 2016) == {"A": 0}          # окна нет (данные позже) — первая комбинация сетки


# --- интеграция: годы, период, принудительное закрытие --------------------------------------------------------------------------

def _variant(par=None, otbor=None):
    base = {"vhod": {"okno": 20, "porog": 1.5}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 10, "stop_atr": 1.5, "cel_atr": 3.0}}
    s1 = {**base, **({"parametry": par} if par else {}), **({"otbor": otbor} if otbor else {})}
    return variant.iz_slovarya({"id": "o1", "S1": s1, "S2": base})


def test_integraciya_gody_i_period_s_otborom():
    ist = S.istochnik_1d(1300, 3)                                        # 2014-06 … 2019-05
    per = ps.Period(pd.Timestamp("2015-03-27"), pd.Timestamp("2019-03-29"), pd.Timestamp("2015-03-27"), 2)
    v = _variant(par={"rezhim": "svoi", "setka": {"vhod.porog": [1.5, 2.0], "vyhod.max_bar": [5, 10]}, "kriterij": "sharpe", "okno_let": 2},
                 otbor={"pribylnost": {"okno_let": 2, "min_summa": 0.0}})
    vyb = {}
    r = ps.schitat_variant(ist, v, per, S.stavka_const, es=(0,), vybory=vyb)[0]
    assert r.period == "01.01.2017-29.03.2019"                           # показатели — с 2017 (окно >= 2 лет от начала разработки)
    assert sorted({k[2] for k in vyb}) == [2017, 2018, 2019] and all(k[0] == "S1" for k in vyb)
    assert r.gody["S1"].keys() == {2017, 2018, 2019}
    # S2 без отбора — оценивается на всей разработке
    r2 = ps.schitat_variant(ist, _variant(), per, S.stavka_const, es=(0,))[0]
    assert r2.period == "27.03.2015-29.03.2019" and r2.S1.port.index[0] >= pd.Timestamp("2015-03-27")


def test_integraciya_pozicii_zakryvayutsya_v_konce_goda():
    ist = S.istochnik_1d(1300, 3)
    per = ps.Period(pd.Timestamp("2015-03-27"), pd.Timestamp("2019-03-29"), pd.Timestamp("2015-03-27"), 2)
    v = _variant(otbor={"pribylnost": {"okno_let": 2, "min_summa": -1e9}})        # все бумаги допущены — проверяем только годовые отрезки
    r = ps.schitat_variant(ist, v, per, S.stavka_const, es=(0,))[0]
    for t in r.S1.bumagi:
        ry = r.S1.ryady[t]
        god = pd.DatetimeIndex(ry["dni"]).year.values
        for g in (2017, 2018):
            last = np.flatnonzero(god == g)[-1]
            assert ry["poz"][last] == 0.0                               # в последний торговый день года позиция закрыта принудительно
