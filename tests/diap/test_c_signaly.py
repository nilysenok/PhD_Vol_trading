"""Ц2а, Т2.6 и Т2.8: события S5 и S6, фильтры, `storony` (контракт C_KONTRAKT.md, раздел 3, п. 5).

Мутации: строгое неравенство касания (low < X вместо low <= X); S6-событие по состоянию, а не по входу в зону;
флаг 0 считается пройденным фильтром.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

KOREN = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("C_SKRIPTY", str(KOREN / "scripts/diap")))
import c_signaly as S  # noqa: E402

NAN = np.nan


def kadry(close, low=None, high=None, atr=2.0, start="2021-03-01 10:00", **stolbcy):
    """Бары одной бумаги; столбцы раздела 2.1 — умолчания NaN (или 0 у флагов)."""
    n = len(close)
    d = pd.DataFrame({"vremya": pd.date_range(start, periods=n, freq="h"), "close": np.asarray(close, float)})
    d["low"] = d["close"] - 0.5 if low is None else np.asarray(low, float)
    d["high"] = d["close"] + 0.5 if high is None else np.asarray(high, float)
    d["open"] = d["close"]
    d["volume"] = 1000.0
    d["atr"] = atr
    d["obem_sr"] = 1000.0
    for imya in ("S2", "S1", "P", "R1", "R2", "vwap_den", "vwap_ned", "vwap_mes"):
        d[imya] = NAN
    for imya in ("tr_bum_50", "tr_bum_100", "tr_bum_200", "tr_rynok_50", "tr_rynok_100", "tr_rynok_200"):
        d[imya] = np.int8(1)
    for k, v in stolbcy.items():
        d[k] = v
    return d


def s5(**kw):
    return {"strategiya": "S5", "urovni": ["P"], "okno_vhoda": ["00:00", "23:59"], **kw}


def s6(**kw):
    return {"strategiya": "S6", "okno_vhoda": ["00:00", "23:59"], **kw}


# ---- S5: четыре строки таблицы раздела 3, п. 5 ----

def test_s5_otskok_s_podtverzhdeniem():
    #            pc>X, low<=X, close>X | касание ровно | low выше X | close ниже X
    close = [102, 101, 102, 101, 102, 99.5]
    low = [101, 99, 101, 100, 101, 99]
    d = kadry(close, low=low, P=100.0)
    r = S.sobytiya(d, s5(rezhim="otskok", podtverzhdenie=True))
    assert list(r["napr"]) == [0, 1, 0, 1, 0, 0]  # бар 3 — low == X ровно: событие; бар 2 — low > X: нет
    assert np.isclose(r["sila"][1], 0.5) and np.isclose(r["sila"][3], 0.5)
    assert list(r["i_urovnya"]) == [-1, 2, -1, 2, -1, -1]
    assert r["napr"].dtype == np.int8 and r["sila"].dtype == np.float64 and r["i_urovnya"].dtype == np.int8


def test_s5_otskok_korotkoe_i_bez_podtverzhdeniya():
    d = kadry([98, 99, 98, 99], high=[99, 100, 99.5, 100], P=100.0)
    r = S.sobytiya(d, s5(rezhim="otskok", podtverzhdenie=True))
    assert list(r["napr"]) == [0, -1, 0, -1]          # high == X — событие
    # без подтверждения: низ бара прошёл уровень, закрытие — нет
    d2 = kadry([102, 99.5], low=[101, 99], P=100.0)
    assert list(S.sobytiya(d2, s5(podtverzhdenie=True))["napr"]) == [0, 0]
    assert list(S.sobytiya(d2, s5(podtverzhdenie=False))["napr"]) == [0, 1]
    assert np.isclose(S.sobytiya(d2, s5(podtverzhdenie=False))["sila"][1], 0.25)


def test_s5_proboj():
    d = kadry([99, 101, 100, 99, 102, 98], P=100.0)
    # подтверждение: pc <= X и close > X; pc == X допустим; короткое — pc >= X и close < X
    r = S.sobytiya(d, s5(rezhim="proboj", podtverzhdenie=True))
    assert list(r["napr"]) == [0, 1, 0, -1, 1, -1]
    # бар 2: pc 101 > X, close 100 не > X и не < X -> нет; бар 3: pc == X, close 99 < X -> короткое
    d2 = kadry([99, 99.5], high=[99.5, 100.5], P=100.0)  # high > X, close < X
    assert list(S.sobytiya(d2, s5(rezhim="proboj", podtverzhdenie=False))["napr"]) == [0, 1]
    assert list(S.sobytiya(d2, s5(rezhim="proboj", podtverzhdenie=True))["napr"]) == [0, 0]
    d3 = kadry([101, 100.5], low=[100.5, 99.5], P=100.0)  # pc >= X, low < X
    assert list(S.sobytiya(d3, s5(rezhim="proboj", podtverzhdenie=False))["napr"]) == [0, -1]


def test_s5_dva_urovnya_na_odnom_bare():
    # сторона уровня — по pc; из двух длинных берётся уровень с наибольшей sila
    d = kadry([110, 110], low=[109, 94], S1=95.0, R1=105.0)
    r = S.sobytiya(d, s5(urovni=["S1", "R1"], rezhim="otskok"))
    assert r["napr"][1] == 1 and r["i_urovnya"][1] == 1 and np.isclose(r["sila"][1], 7.5)  # S1: |110-95|/2
    assert S.sobytiya(d, s5(urovni=["R1"]))["i_urovnya"][1] == 3
    # на одном баре длинное по одному уровню и короткое по другому: обе стороны — события нет
    d2 = kadry([100, 100], low=[99, 94], high=[101, 106], S1=95.0, R1=105.0)
    r2 = S.sobytiya(d2, s5(urovni=["S1", "R1"], rezhim="otskok"))
    assert r2["napr"][1] == 0 and r2["sila"][1] == 0 and r2["i_urovnya"][1] == -1
    assert r2["napr_syroj"][1] == 0
    # один уровень в режиме пробоя без подтверждения при pc == X: обе стороны сразу -> события нет
    d3 = kadry([100, 100], low=[99, 99], high=[101, 101], P=100.0)
    assert S.sobytiya(d3, s5(rezhim="proboj", podtverzhdenie=False))["napr"][1] == 0


@pytest.mark.parametrize("urovni,x,ozhid", [
    (["S1", "P"], {"S1": 99.0, "P": 101.0}, 1), (["S1", "P"], {"S1": 101.0, "P": 99.0}, 1),   # не по близости цены: по порядку
    (["R1", "R2"], {"R1": 99.0, "R2": 101.0}, 3), (["S2", "R2"], {"S2": 101.0, "R2": 99.0}, 0)])
@pytest.mark.parametrize("storona", [1, -1])
def test_s5_ravnaya_sila_dvuh_urovnej_beretsya_pervyj_po_poryadku_S2_S1_P_R1_R2(urovni, x, ozhid, storona):
    """Правило: при равной `sila` двух уровней одной стороны берётся уровень с меньшим номером в порядке S2, S1, P, R1, R2."""
    if storona == 1:   # pc 102 выше обоих уровней, low достаёт до обоих, close 100 в середине: |100 − 99| = |100 − 101|
        d = kadry([102, 100], low=[101, 98.5], **x)
    else:              # pc 98 ниже обоих, high достаёт до обоих
        d = kadry([98, 100], high=[99, 101.5], **x)
    r = S.sobytiya(d, s5(urovni=urovni, rezhim="otskok", podtverzhdenie=False))
    assert r["napr"][1] == storona and r["i_urovnya"][1] == ozhid and np.isclose(r["sila"][1], 0.5)


def test_s5_nan_i_pervyj_bar():
    d = kadry([102, 101, 101], low=[101, 99, 99], P=[100.0, 100.0, NAN], atr=[2.0, NAN, 2.0])
    r = S.sobytiya(d, s5())
    assert list(r["napr"]) == [0, 0, 0]  # у первого бара нет pc; atr NaN; уровень NaN
    d2 = kadry([102, 101], low=[101, 99], P=100.0, atr=0.0)
    assert list(S.sobytiya(d2, s5())["napr"]) == [0, 0]  # atr == 0 — sila не определена


def test_s5_uroven_zadan_podmnozhestvom():
    d = kadry([102, 101], low=[101, 99], P=100.0, S1=95.0)
    assert list(S.sobytiya(d, s5(urovni=["S1"]))["napr"]) == [0, 0]
    assert list(S.sobytiya(d, s5(urovni=["P"]))["napr"]) == [0, 1]


# ---- S6 ----

def test_s6_vhod_v_zonu_a_ne_sostoyanie():
    close = [100, 98, 97, 100, 98, 102, 103, 100]
    d = kadry(close, vwap_den=100.0)
    r = S.sobytiya(d, s6(rezhim="otskok", otkl_atr=1.0))
    # граница 98 = 100 - 1*2 — событие; бар 2 остаётся в зоне — события нет; 102 — верхняя граница; 103 — состояние
    assert list(r["napr"]) == [0, 1, 0, 0, 1, -1, 0, 0]
    assert np.isclose(r["sila"][1], 1.0) and np.isclose(r["sila"][4], 1.0)
    assert set(r["i_urovnya"]) == {-1}
    p = S.sobytiya(d, s6(rezhim="proboj", otkl_atr=1.0))
    assert list(p["napr"]) == [0, -1, 0, 0, -1, 1, 0, 0]
    assert S.sobytiya(d, s6(otkl_atr=2.0))["napr"].sum() == 0  # порог 4 — нет событий


def test_s6_vybor_vwap_i_nan():
    d = kadry([100, 98, 100, 98], vwap_den=100.0, vwap_ned=[100.0, 100.0, 100.0, NAN])
    assert list(S.sobytiya(d, s6(vwap="den"))["napr"]) == [0, 1, 0, 1]
    assert list(S.sobytiya(d, s6(vwap="ned"))["napr"]) == [0, 1, 0, 0]
    assert S.sobytiya(d, s6(vwap="mes"))["napr"].sum() == 0  # NaN — события нет


# ---- Т2.8 фильтры и `storony` ----

def test_storony_long():
    d = kadry([100, 98, 100, 102], vwap_den=100.0)
    r = S.sobytiya(d, s6(storony="long"))
    assert list(r["napr"]) == [0, 1, 0, 0] and list(r["napr_syroj"]) == [0, 1, 0, 0]
    assert list(S.sobytiya(d, s6(storony="obe"))["napr"]) == [0, 1, 0, -1]


def test_okno_vhoda_tolko_na_vhod():
    d = kadry([100, 98, 100, 98], vwap_den=100.0, start="2021-03-01 10:00")  # 10:00 11:00 12:00 13:00
    r = S.sobytiya(d, s6(okno_vhoda=["11:00", "13:00"]))
    assert list(r["napr"]) == [0, 1, 0, 0]               # 13:00 — правая граница не входит
    assert list(r["napr_syroj"]) == [0, 1, 0, 1]         # выход «protiv» окно не режет
    assert list(S.sobytiya(d, s6(okno_vhoda=["11:01", "13:00"]))["napr"]) == [0, 0, 0, 0]


def test_filtr_obem():
    d = kadry([100, 98, 100, 98], vwap_den=100.0, volume=[1, 1500, 1, 999.0], obem_sr=[1000.0, 1000.0, 1000.0, 1000.0])
    assert list(S.sobytiya(d, s6(filtr_obem=1.5))["napr"]) == [0, 1, 0, 0]
    assert list(S.sobytiya(d, s6(filtr_obem=0.9))["napr"]) == [0, 1, 0, 1]
    d2 = d.assign(obem_sr=NAN)
    assert S.sobytiya(d2, s6(filtr_obem=0.1))["napr"].sum() == 0


def test_filtr_rynok_flag_nol_ne_prohodit():
    c = [100, 98, 100, 102, 100, 98]
    flagi = np.array([0, 0, 0, 0, 0, 0], np.int8)
    d = kadry(c, vwap_den=100.0, tr_rynok_200=flagi)
    for rezhim in ("vyshe", "po_storone"):
        r = S.sobytiya(d, s6(filtr_rynok=rezhim))
        assert r["napr"].sum() == 0 and np.abs(r["napr_syroj"]).sum() == 3  # сырое событие остаётся для «protiv»
    plus, minus = np.ones(6, np.int8), -np.ones(6, np.int8)
    assert list(S.sobytiya(d.assign(tr_rynok_200=plus), s6(filtr_rynok="vyshe"))["napr"]) == [0, 1, 0, -1, 0, 1]
    assert list(S.sobytiya(d.assign(tr_rynok_200=plus), s6(filtr_rynok="po_storone"))["napr"]) == [0, 1, 0, 0, 0, 1]
    assert list(S.sobytiya(d.assign(tr_rynok_200=minus), s6(filtr_rynok="po_storone"))["napr"]) == [0, 0, 0, -1, 0, 0]
    assert S.sobytiya(d.assign(tr_rynok_200=minus), s6(filtr_rynok="vyshe"))["napr"].sum() == 0
    # длина SMA выбирает столбец
    d50 = d.assign(tr_rynok_50=plus)
    assert S.sobytiya(d50, s6(filtr_rynok="vyshe", rynok_sma=50))["napr"].sum() == 1
    assert S.sobytiya(d50, s6(filtr_rynok="vyshe", rynok_sma=200))["napr"].sum() == 0


def test_filtr_trend_po_trendu_i_protiv():
    c = [100, 98, 100, 102]
    d = kadry(c, vwap_den=100.0)
    up, nol = np.ones(4, np.int8), np.zeros(4, np.int8)
    assert list(S.sobytiya(d.assign(tr_bum_200=up), s6(filtr_trend="po_trendu"))["napr"]) == [0, 1, 0, 0]
    assert list(S.sobytiya(d.assign(tr_bum_200=up), s6(filtr_trend="protiv"))["napr"]) == [0, 0, 0, -1]
    assert S.sobytiya(d.assign(tr_bum_200=nol), s6(filtr_trend="po_trendu"))["napr"].sum() == 0
    assert S.sobytiya(d.assign(tr_bum_200=nol), s6(filtr_trend="protiv"))["napr"].sum() == 0


def test_filtr_ne_zakryvaet_poziciyu_i_ne_menyaet_syroe():
    d = kadry([100, 98, 100, 102], vwap_den=100.0, tr_rynok_200=np.zeros(4, np.int8))
    r_bez = S.sobytiya(d.assign(tr_rynok_200=np.ones(4, np.int8)), s6())
    r_s = S.sobytiya(d, s6(filtr_rynok="vyshe"))
    assert list(r_s["napr_syroj"]) == list(r_bez["napr_syroj"]) and r_s["napr"].sum() == 0


def test_bezopasnost_k_budushemu():
    """Событие бара t зависит только от строк <= t: порча баров после T не меняет napr[:T+1]."""
    rng = np.random.default_rng(7)
    c = 100 + np.cumsum(rng.normal(0, 1, 60))
    d = kadry(c, low=c - 0.7, high=c + 0.7, P=100.0, S1=98.0, R1=102.0, vwap_den=100.0)
    for op in (s5(urovni=["S1", "P", "R1"]), s6(), s5(rezhim="proboj", urovni=["S1", "R1"])):
        r0 = S.sobytiya(d, op)
        t = 30
        d2 = d.copy()
        d2.loc[t + 1:, ["close", "low", "high", "volume", "vwap_den", "atr"]] = [150.0, 140.0, 160.0, 5.0, 80.0, 9.0]
        r1 = S.sobytiya(d2, op)
        for k in ("napr", "sila", "i_urovnya", "napr_syroj"):
            assert np.array_equal(r0[k][: t + 1], r1[k][: t + 1])
