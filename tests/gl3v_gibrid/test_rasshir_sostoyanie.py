"""Признаки состояния Z04: известный ответ на синтетике, NaN без подстановок, подмена данных после d и мутация «сдвиг на +1 день» (утечка). Файлов и сети нет."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import rasshir_sdvig as SD, rasshir_sostoyanie as S

N = 300
D = pd.Timestamp("2020-12-31")


def istoriya(jump_share=0.3) -> pd.DataFrame:
    """17 бумаг, rv_k = exp(k + 0.1·i): ln RV растёт на 1 в день; jump = доля · rv."""
    dates = pd.bdate_range("2020-01-01", periods=N)
    rows = [(f"T{i:02d}", d, float(np.exp(k + 0.1 * i)), jump_share * float(np.exp(k + 0.1 * i)), 1.0, 10.0 + k) for i in range(17) for k, d in enumerate(dates)]
    return pd.DataFrame(rows, columns=["ticker", "date", "rv", "jump", "bv", "close"])


def test_izvestnyj_otvet_urovnya_i_ranga():
    f = S.priznaki(istoriya()).sort_values(["ticker", "date"]).reset_index(drop=True)
    t = f[f["ticker"] == "T00"].reset_index(drop=True)
    assert t["s_ur22"].isna().sum() == 21 and t.loc[21:, "s_ur22"].eq(10.5).all()  # ln RV_k − среднее по k−21…k = 10,5
    assert t["s_ur66"].isna().sum() == 65 and np.allclose(t.loc[65:, "s_ur66"], 32.5)
    assert t["s_rang252"].isna().sum() == 251 and (t.loc[251:, "s_rang252"] == 1.0).all()  # день — максимум окна
    assert np.allclose(t.loc[251:, "s_rynok_otkl"], 125.5)  # ряд рынка растёт на 1 в день


def test_skachok_dolya_i_flag():
    lo = S.priznaki(istoriya(0.3))
    hi = S.priznaki(istoriya(0.6))
    assert np.allclose(lo["s_skachok"], 0.3) and (lo["s_skachok_flag"] == 0).all()
    assert (hi["s_skachok_flag"] == 1).all()


def test_nol_rv_daet_nan_a_ne_podstanovku():
    h = istoriya()
    k = h.index[(h["ticker"] == "T03")][100]
    h.loc[k, "rv"] = 0.0
    f = S.priznaki(h).sort_values(["ticker", "date"]).reset_index(drop=True)
    t = f[f["ticker"] == "T03"].reset_index(drop=True)
    assert t.loc[100:121, "s_ur22"].isna().all() and t.loc[122, "s_ur22"] == 10.5  # окно с пустым днём — NaN, затем снова число
    assert t.loc[100, "s_skachok"] != t.loc[100, "s_skachok"]  # доля при rv = 0 не определена


def test_rynok_trebuet_minimum_bumag():
    h = istoriya()
    h = h[(h["ticker"] < "T05") | (h["date"] < pd.Timestamp("2020-03-01"))]  # после 01.03 остаются 5 бумаг
    f = S.priznaki(h)
    assert f[f["date"] >= "2020-03-01"]["s_rynok"].isna().all() and f[f["date"] < "2020-03-01"]["s_rynok"].notna().all()


def proverit(fn) -> int:
    n = SD.utechka_sostoyaniya(fn, istoriya(), S.STOLBCY, D)
    assert n == 0, f"значения на даты ≤ D зависят от данных после D: {n} ячеек"
    return n


def sdvig_na_plyus_den(h: pd.DataFrame) -> pd.DataFrame:
    """Мутант: признак строки d берётся с даты d+1 (утечка)."""
    f = S.priznaki(h).sort_values(["ticker", "date"]).reset_index(drop=True)
    f[S.STOLBCY] = f.groupby("ticker")[S.STOLBCY].shift(-1)
    return f


def test_priznaki_ne_zavisyat_ot_dannyh_posle_d():
    assert proverit(S.priznaki) == 0


def test_mutaciya_sdvig_na_plyus_den_lovitsya():
    with pytest.raises(AssertionError):
        proverit(sdvig_na_plyus_den)
    assert SD.utechka_sostoyaniya(sdvig_na_plyus_den, istoriya(), S.STOLBCY, D) > 0


def test_podmena_posle_ne_trogaet_do():
    h = istoriya()
    m = SD.podmena_posle(h, D)
    assert m.loc[h["date"] <= D, ["rv", "jump", "bv", "close"]].equals(h.loc[h["date"] <= D, ["rv", "jump", "bv", "close"]])
    assert (m.loc[h["date"] > D, "rv"] != h.loc[h["date"] > D, "rv"]).all()


def test_korrelyaciya_lovit_utechku_i_propuskaet_chestnyj():
    h = istoriya()
    rng = np.random.default_rng(3)
    h["rv"] = np.exp(rng.normal(size=len(h)))  # шум: rv_{d+s} независимы
    p = h[["ticker", "date"]].copy()
    lnrv = np.log(h["rv"].to_numpy())
    p["chestnyj"] = lnrv  # знает день d: корреляция при s = 0
    p["utechka"] = h.assign(l=lnrv).groupby("ticker")["l"].shift(-1).to_numpy()  # знает день d+1
    r = SD.korrelyaciya(p, ["chestnyj", "utechka"], h).set_index("stolbec")
    assert r.loc["chestnyj", "smax"] == 0 and r.loc["chestnyj", "verdikt"] == "ок"
    assert r.loc["utechka", "smax"] == 1 and r.loc["utechka", "verdikt"] == "утечка?"


def test_razbros_trex_komponent_izvestnyj_otvet():
    p = pd.DataFrame({"f_harj": [1.0, 2.0, -1.0], "f_lgbm": [1.0, 4.0, 1.0], "f_xgb": [1.0, 1.0, 1.0]})
    r = S.razbros(p)
    assert r.iloc[0] == 0.0 and r.iloc[1] == pytest.approx(np.std(np.log([2.0, 4.0, 1.0]), ddof=1))
    assert np.isnan(r.iloc[2])  # f ≤ 0 — не определено
    assert S.razbros(p[["f_harj"]]).isna().all()  # нет компонент (до 2017 года)
