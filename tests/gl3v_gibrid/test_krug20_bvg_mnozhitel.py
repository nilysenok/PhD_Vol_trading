"""Круг 20, части Б и В (Z46, К23): множитель слоёв Цб и Эк (`pravila_cb.sloj_cb` = `pravila_ms.sloj_ms`) на синтетике: «в лоб» (среднее по бумагам rv/Э⁰ по известным строкам ячейки tp ≤ d₀ первой даты месяца, стягивание n/(n + 30), строки гэпа и выходных сессий не входят),
нейтральность без событий, прогноз на d не меняется при подмене rv со строк tp > d и событий, не известных на d. Мутация (в): множитель оценён со строками tp > d (крючок `pravila_ps.data_ocenki`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_cb as PC, pravila_ek as PE, pravila_ps as PPS

TICKERS, ND, H = tuple("ABCDEFG"), 300, 5
CAL = pd.bdate_range("2018-01-02", periods=ND + 40)
SOB = [(30, 52), (95, 118), (160, 182), (215, 240)]  # (индекс публикации календаря, индекс дня события)


def tabl(ev, shift=0) -> pd.DataFrame:
    return pd.DataFrame([(CAL[x + shift], "planovoe", CAL[a], pd.NaT) for a, x in ev], columns=PC.STOLBCY)


def sint_panel(seed=1):
    """Будни подряд, tp — через H сессий; Э⁰ случайное, rv выше в ячейке; гэп каждая 11-я строка бумаги, выходные — каждая 13-я."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame([dict(ticker=t, date=CAL[j], tp=CAL[j + H], j=j) for t in TICKERS for j in range(ND)])
    d["yach"] = PC.yach_cb(d["date"], d["tp"], tabl(SOB), CAL)
    d["E0"] = np.exp(rng.normal(np.log(1e-4), 0.3, len(d)))
    d["rv"] = d["E0"] * np.exp(rng.normal(0.1, 0.5, len(d)) + 0.5 * d["yach"])
    d["gap"], d["ex"] = (d["j"] % 11 == 5).astype(float), (d["j"] % 13 == 7)
    d["g2"] = 3e-5 * d["gap"]
    d["E"] = d["E0"] + d["g2"]
    return d


def args(d):
    return (d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), pd.Categorical(d["ticker"]).codes, d["E"].to_numpy(float), d["E0"].to_numpy(float), d["yach"].to_numpy(), d["gap"].to_numpy(), d["ex"].to_numpy())


def oracle_m(d):
    """Множитель «в лоб»: d₀ — первая дата панели в месяце строки; известные строки — tp ≤ d₀, в ячейке, не гэп и не выходные; по бумагам среднее rv/Э⁰, среднее по бумагам, 1 + n/(n + 30)(среднее − 1)."""
    eff = np.where(~((d["gap"] == 1) | d["ex"]), d["yach"], 0).astype(int)
    D = np.sort(d["date"].unique())
    mes = pd.Series(D).dt.to_period("M")
    d0 = {m: D[np.flatnonzero(mes == m)[0]] for m in mes.unique()}
    out = np.ones(len(d))
    for i, r in enumerate(d.itertuples()):
        if eff[i] == 0:
            continue
        k = (d["tp"].to_numpy() <= d0[pd.Period(r.date, "M")]) & (eff == 1)
        if k.any():
            out[i] = 1.0 + k.sum() / (k.sum() + 30.0) * ((d["rv"] / d["E0"])[k].groupby(d["ticker"][k]).mean().mean() - 1.0)
    return out


def test_mnozhitel_v_lob_gep_i_vyhodnye_ne_menyayutsya_i_E_E0_umnozhayutsya():
    d = sint_panel()
    r = PC.sloj_cb(*args(d))
    np.testing.assert_allclose(r["m"], oracle_m(d), rtol=1e-12)
    assert np.abs(r["m"] - 1).max() > 0.1 and (r["m"] != 1).sum() > 10
    np.testing.assert_allclose(r["E"], d["E"] * r["m"], rtol=1e-14)
    np.testing.assert_allclose(r["E0"], d["E0"] * r["m"], rtol=1e-14)
    assert (r["m"][((d["gap"] == 1) | d["ex"]).to_numpy()] == 1).all() and (r["m"][d["yach"].to_numpy() == 0] == 1).all()


def test_bez_sobytij_sloj_nejtralen_i_ek_ravno_cb_po_ustrojstvu():
    d = sint_panel()
    pust = tabl([])
    d0 = d.assign(yach=PC.yach_cb(d["date"], d["tp"], pust, CAL))
    z = PC.sloj_cb(*args(d0))
    assert (z["m"] == 1.0).all() and (z["n"] == 0).all() and (z["E"] == d["E"].to_numpy()).all()
    t = tabl(SOB).assign(vid=PE.VID)
    np.testing.assert_array_equal(PE.yach_ek(d["date"], d["tp"], t, CAL), PC.yach_cb(d["date"], d["tp"], tabl(SOB), CAL))  # устройство одно; различается только таблица событий


def podmena(d, k):
    """rv со строк tp > даты номер k ×3,7; Э⁰ со строк date > k ×1,7; события, не известные на d (публикация ≥ d), сдвинуты на 3 сессии вперёд."""
    x = d.copy()
    x.loc[x["tp"] > CAL[k], "rv"] *= 3.7
    x.loc[x["date"] > CAL[k], "E0"] *= 1.7
    x["E"] = x["E0"] + x["g2"]
    t = pd.DataFrame([(CAL[e if a < k else e + 3], "planovoe", CAL[a], pd.NaT) for a, e in SOB], columns=PC.STOLBCY)
    x["yach"] = PC.yach_cb(x["date"], x["tp"], t, CAL)
    return x


def utechka(d, k):
    a = PC.sloj_cb(*args(d))
    b = PC.sloj_cb(*args(podmena(d, k)))
    ok = (d["date"] <= CAL[k]).to_numpy()
    return max(float(np.abs(a[s][ok] - b[s][ok]).max()) for s in ("E", "E0", "m", "n", "yach")), a


@pytest.mark.parametrize("k", [118, 185, 196])
def test_utechka_sintetika_prognoz_na_d_ne_menyaetsya(k):
    d = sint_panel()
    u, a = utechka(d, k)
    ok = (d["date"] <= CAL[k]).to_numpy()
    assert u == 0.0 and np.abs(a["m"][ok] - 1).max() > 0.01  # слой действует на проверяемых строках


def test_mutaciya_v_mnozhitel_so_strokami_tp_bolshe_d_lovitsya(monkeypatch):
    d = sint_panel()
    k = 180  # событие 3 — день 182 (тот же месяц), опубликовано на 160; строки ячейки с date ≤ d есть (tp = 182 при date = 177), их tp > d
    assert utechka(d, k)[0] == 0.0
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "data_ocenki", lambda D: pd.Series(np.asarray(D, "datetime64[ns]")).groupby(np.asarray(D, "datetime64[ns]").astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]"))
        assert utechka(d, k)[0] > 0  # оценка строки месяца видит строки конца месяца (tp > d)
