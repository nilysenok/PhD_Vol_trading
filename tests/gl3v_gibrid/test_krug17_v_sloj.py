"""Круг 17, часть В (Z32, К20): слой Об (`pravila_ob`). Известные ответы: код ячейки по признаку объёма (строки вне ряда объёма — отказ), множитель «в лоб» (среднее по бумагам rv/Э⁰ по известным строкам ячейки tp ≤ d₀ первой даты месяца, n/(n + 30), строки гэпа и выходных сессий не входят, правила «252 дат» нет),
постоянство в месяце, множитель к Э и Э⁰ (g² не трогается); нейтральность без признака; «прогноз на d не меняется при подмене rv со строк tp > d и признака со строк date > d»;
мутация (в) — множитель оценён со строками tp > d (крючок `pravila_ps.data_ocenki`) ловится."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_ob as PB, pravila_ps as PPS

TICKERS = tuple("ABCDEFG")
ND = 300


def sint_panel(seed=1):
    """Будни подряд, tp — следующий день; Э⁰ случайное, rv = Э⁰·ln-норм. (в ячейке выше), гэп каждая 11-я строка бумаги, выходные — каждая 13-я; признак «всплеск» у ≈ 12 % строк."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=ND + 1)
    rows = [dict(ticker=t, date=cal[j], tp=cal[j + 1], j=j) for t in TICKERS for j in range(ND)]
    d = pd.DataFrame(rows)
    d["flag"] = (rng.random(len(d)) < 0.12).astype(int)
    d["E0"] = np.exp(rng.normal(np.log(1e-4), 0.3, len(d)))
    d["rv"] = d["E0"] * np.exp(rng.normal(0.1, 0.5, len(d)) + 0.4 * d["flag"])
    d["gap"], d["ex"] = (d["j"] % 11 == 5).astype(float), (d["j"] % 13 == 7)
    d["g2"] = 3e-5 * d["gap"]
    d["E"] = d["E0"] + d["g2"]
    return d


def args(d, yach):
    return (d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), pd.Categorical(d["ticker"]).codes, d["E"].to_numpy(float), d["E0"].to_numpy(float), np.asarray(yach), d["gap"].to_numpy(), d["ex"].to_numpy())


def oracle_m(d, yach):
    """Множитель «в лоб»: d₀ — первая дата панели в месяце строки; известные строки — tp ≤ d₀, в ячейке, не гэп и не выходные; по бумагам среднее rv/Э⁰, среднее по бумагам с известными строками, 1 + n/(n + 30)(среднее − 1)."""
    eff = np.where(~((d["gap"] == 1) | d["ex"]), yach, 0).astype(int)
    D = np.sort(d["date"].unique())
    mes = pd.Series(D).dt.to_period("M")
    d0 = {m: D[np.flatnonzero(mes == m)[0]] for m in mes.unique()}
    out = np.ones(len(d))
    for i, r in enumerate(d.itertuples()):
        if eff[i] == 0:
            continue
        k = (d["tp"].to_numpy() <= d0[pd.Period(r.date, "M")]) & (eff == 1)
        if not k.any():
            continue
        q = (d["rv"] / d["E0"])[k].groupby(d["ticker"][k]).mean()
        out[i] = 1.0 + k.sum() / (k.sum() + 30.0) * (q.mean() - 1.0)
    return out


# ---- ячейка и множитель -------------------------------------------------------------------------------------------------------------------------
def test_yacheiki_kod_po_priznaku_i_otkaz_bez_priznaka():
    P = pd.DataFrame(dict(ticker=["A", "A", "B", "B"], date=pd.to_datetime(["2020-01-02", "2020-01-03"] * 2), vsplesk=[1, 0, 0, 1], vsplesk_k=[0, 1, 1, 0]))
    t, dt = ["B", "A", "B", "A"], pd.to_datetime(["2020-01-03", "2020-01-02", "2020-01-02", "2020-01-03"])
    np.testing.assert_array_equal(PB.yacheiki(t, dt, P), [1, 1, 0, 0])
    np.testing.assert_array_equal(PB.yacheiki(t, dt, P, kontrol=True), [0, 0, 1, 1])
    with pytest.raises(ValueError):
        PB.yacheiki(["A"], pd.to_datetime(["2020-01-06"]), P)  # даты нет в ряду объёма — подстановки нет


def test_mnozhitel_v_lob_gep_i_vyhodnye_ne_menyayutsya_net_pravila_252_dat():
    d = sint_panel()
    y = d["flag"].to_numpy()
    r = PB.sloj_ob(*args(d, y))
    np.testing.assert_allclose(r["m"], oracle_m(d, y), rtol=1e-12)
    assert np.abs(r["m"] - 1).max() > 0.01 and (r["m"][(d["j"] < 100).to_numpy() & (y > 0)] != 1.0).any()  # слой не вырожден и действует рано, без порога дат
    np.testing.assert_allclose(r["E"], d["E"] * r["m"], rtol=1e-14)
    np.testing.assert_allclose(r["E0"], d["E0"] * r["m"], rtol=1e-14)
    bad = ((d["gap"] == 1) | d["ex"]).to_numpy()
    assert (r["m"][bad] == 1).all() and (r["yach"][bad] == 0).all() and (r["m"][y == 0] == 1).all()  # g² и ячейки выходных сессий не тронуты; вне ячейки — единица
    np.testing.assert_allclose((r["E"] - r["E0"])[~bad & (y == 0)], d["g2"][~bad & (y == 0)], atol=1e-18)


def test_mnozhitel_postoyanen_v_mesyace_i_bez_priznaka_sloj_nejtralen():
    d = sint_panel()
    r = PB.sloj_ob(*args(d, d["flag"].to_numpy()))
    g = pd.DataFrame(dict(m=r["m"], mes=d["date"].dt.to_period("M"), y=r["yach"])).query("y > 0").groupby("mes")["m"].nunique()
    assert (g == 1).all() and len(g) > 8
    z = PB.sloj_ob(*args(d, np.zeros(len(d), int)))
    assert (z["m"] == 1.0).all() and (z["n"] == 0).all() and (z["E"] == d["E"].to_numpy()).all()


def test_plohie_vhody_otkaz():
    d = sint_panel()
    a = list(args(d, d["flag"].to_numpy()))
    a[2] = a[2].copy()
    a[2][3] = 0.0
    with pytest.raises(ValueError):
        PB.sloj_ob(*a)


# ---- утечка и мутация (в) ---------------------------------------------------------------------------------------------------------------------
def podmena(d, k):
    """rv со строк tp > даты номер k ×3,7; Э⁰ и признак со строк date > k заменены (Э⁰ ×1,7, признак инвертирован)."""
    x = d.copy()
    x.loc[x["j"] + 1 > k, "rv"] *= 3.7
    m = x["j"] > k
    x.loc[m, "E0"] *= 1.7
    x.loc[m, "flag"] = 1 - x.loc[m, "flag"]
    x["E"] = x["E0"] + x["g2"]
    return x


def utechka(d, k=285):
    a = PB.sloj_ob(*args(d, d["flag"].to_numpy()))
    x = podmena(d, k)
    b = PB.sloj_ob(*args(x, x["flag"].to_numpy()))
    ok = (d["j"] <= k).to_numpy()
    return max(float(np.abs(a[s][ok] - b[s][ok]).max()) for s in ("E", "E0", "m", "n", "yach")), a, b


@pytest.mark.parametrize("k", [150, 285, 292])
def test_utechka_sintetika_prognoz_na_d_ne_menyaetsya(k):
    d = sint_panel()
    u, a, b = utechka(d, k)
    ok = (d["j"] <= k).to_numpy()
    assert u == 0.0 and np.abs(a["m"][ok] - 1).max() > 0.01 and np.abs(a["m"][~ok] - b["m"][~ok]).max() > 0  # слой действует; подмена меняет результат после d


def test_mutaciya_v_mnozhitel_so_strokami_tp_bolshe_d_lovitsya(monkeypatch):
    d = sint_panel()
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "data_ocenki", lambda D: pd.Series(np.asarray(D, "datetime64[ns]")).groupby(np.asarray(D, "datetime64[ns]").astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]"))
        assert utechka(d)[0] > 0  # оценка строки месяца видит строки конца месяца (tp > d)
