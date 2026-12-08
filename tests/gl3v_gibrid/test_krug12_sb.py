"""Круг 12 (Z19, К15): слой Сб — годовщина скачка. Известные ответы: календарный год Y − 1, окно ±5 суток вокруг t′ + 1 год, 29 февраля, граница года, строки без скачков; контроль (флаг +125 строк по бумаге);
«прогноз на d не меняется при подмене всех rv со строк tp > d» (флаг известен задолго до d); мутация (г) — годовщина из того же (или будущего) года; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import pravila_sb as PSB


def skach(*pairs):
    return pd.DataFrame([dict(ticker=t, t=pd.Timestamp(d)) for t, d in pairs])


def flag(sk, tps, tick="A"):
    return PSB.flag([tick] * len(tps), pd.to_datetime(tps).to_numpy("datetime64[ns]"), sk)


def test_godovshchina_kalendarnyj_god_y_minus_1_i_okno_pyat_sutok():
    sk = skach(("A", "2019-03-12"))
    # t′ + 1 год = 2020-03-12; |tp − 2020-03-12| ≤ 5 сутки; год tp = 2020, год t′ = 2019
    tps = ["2020-03-07", "2020-03-06", "2020-03-12", "2020-03-17", "2020-03-18", "2019-03-14", "2021-03-12"]
    np.testing.assert_array_equal(flag(sk, tps), [True, False, True, True, False, False, False])  # 2019-03-14: тот же год; 2021: нужен скачок 2020 года


def test_vysokosnyj_den_i_granica_goda():
    sk = skach(("A", "2020-02-29"), ("A", "2018-12-30"), ("A", "2019-01-02"))
    np.testing.assert_array_equal(flag(sk, ["2021-02-28", "2021-03-05", "2021-03-06"]), [True, True, False])  # 29.02.2020 + 1 год = 28.02.2021 (±5)
    # скачок 30.12.2018 (год 2018) не годовщина для tp = 2020-01-02 (нужен 2019 год), хотя t′ + 1 год = 30.12.2019 в пределах 5 суток; скачок 02.01.2019 — годовщина
    np.testing.assert_array_equal(flag(sk, ["2020-01-02"]), [True])
    np.testing.assert_array_equal(flag(skach(("A", "2018-12-30")), ["2020-01-02"]), [False])


def test_drugaya_bumaga_i_bez_skachkov():
    sk = skach(("A", "2019-03-12"))
    np.testing.assert_array_equal(PSB.flag(["A", "B", "B"], pd.to_datetime(["2020-03-12"] * 3).to_numpy("datetime64[ns]"), sk), [True, False, False])
    assert not PSB.flag(["A"], np.array(["2020-03-12"], "datetime64[ns]"), pd.DataFrame(dict(ticker=[], t=pd.to_datetime([])))).any()


def test_kontrol_flag_sdvinut_na_125_strok_po_bumage():
    sk = skach(("A", "2019-03-12"), ("B", "2019-03-12"))
    tps = pd.bdate_range("2020-01-01", periods=300)
    tick = ["A"] * 300 + ["B"] * 300
    tp = np.r_[tps, tps].astype("datetime64[ns]")
    f, k = PSB.flag(tick, tp, sk), PSB.flag(tick, tp, sk, PSB.SDVIG_KONTROL)
    assert PSB.SDVIG_KONTROL == 125 and f.sum() > 0
    np.testing.assert_array_equal(k[:300], np.roll(f[:300], 125))
    np.testing.assert_array_equal(k[300:], np.roll(f[300:], 125))
    np.testing.assert_array_equal(PSB.yach_sb([True, False]), [1, 0])


def test_flag_ne_zavisit_ot_rv_posle_d_i_znaet_do_d():
    """t′ ≤ tp − 360 суток, а tp ≤ d + 32 суток: годовщина известна на d с запасом больше 300 суток (скачок t′ — всегда строка с датой прогноза < d)."""
    sk = skach(("A", "2019-03-12"))
    tp = pd.Timestamp("2020-03-17")
    d = tp - pd.Timedelta(days=32)
    assert PSB.flag(["A"], np.array([tp], "datetime64[ns]"), sk)[0] and (d - pd.Timestamp("2019-03-12")).days > 300


def test_mutaciya_g_godovshchina_iz_togo_zhe_goda_lovitsya(monkeypatch):
    sk = skach(("A", "2020-03-12"))  # скачок в год tp: будущее для строк с d < 2020-03-12
    tp = np.array(["2020-03-14"], "datetime64[ns]")
    assert not PSB.flag(["A"], tp, sk)[0]  # настоящий слой: скачка 2019 года нет — флага нет
    with monkeypatch.context() as mp:
        mp.setattr(PSB, "godov_nazad", lambda: 0)
        assert PSB.flag(["A"], tp, sk)[0]  # мутант: скачок самой даты цели (после d) даёт флаг — известный ответ нарушен
