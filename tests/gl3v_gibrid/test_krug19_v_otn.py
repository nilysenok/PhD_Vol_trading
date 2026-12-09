"""Круг 19, часть В (Z40, К22): относительный множитель ячейки (`pravila_otn`). Известные ответы на синтетике: общий рост rv/f во всех строках (и во времени) — множитель 1; повышенный rv/f только в ячейке — 1 + n/(n + 30)·(отношение − 1);
окно ровно 504 известные даты; ячейка без строк — 1; строки гэпа и выходных сессий не входят ни в оценку, ни в применение; строки tp > d₀ не влияют; Осо до 252 дат — 1.
Мутации: (а) знаменатель по всей истории, (б) числитель и знаменатель по разным окнам, (в) строки tp > d₀ (крючок `izvestna` и `pravila_ps.data_ocenki`), (г) множитель не относительный — каждая ловится."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_otn as PO, pravila_ps as PPS

NT, ND = 4, 700


def panel(rvf, yach_fn, seed=0):
    """Будни подряд, tp — следующий день (h = 1), Э⁰ = 1; `rvf(j, t)` — rv/f строки бумаги t даты j; `yach_fn(j, t)` — ячейка."""
    cal = pd.bdate_range("2017-01-02", periods=ND + 1)
    d = pd.DataFrame([dict(ticker=t, date=cal[j], tp=cal[j + 1], j=j, t=t) for t in range(NT) for j in range(ND)])
    d["rv"] = [rvf(j, t) for j, t in zip(d["j"], d["t"])]
    d["y"] = [yach_fn(j, t) for j, t in zip(d["j"], d["t"])]
    d["E0"] = 1.0
    d["gap"], d["ex"] = 0.0, False
    return d


def args(d, y=None):
    return (d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), d["t"].to_numpy(), d["E0"].to_numpy(float), d["E0"].to_numpy(float),
            (d["y"] if y is None else y).to_numpy(int), d["gap"].to_numpy(), d["ex"].to_numpy())


def oracle(d, okno_chisl=504, okno_znam=504):
    """Множитель «в лоб» (по условию карточки): d₀ — первая дата панели месяца; известные даты — с tp ≤ d₀ (по порядку), окно — последние `okno` из них; среднее по бумагам средних rv/f; без гэпа и выходных."""
    ok = ~((d["gap"] == 1) | d["ex"])
    y = np.where(ok, d["y"], 0)
    D = np.sort(d["date"].unique())
    mes = pd.Series(D).dt.to_period("M")
    d0 = {m: D[np.flatnonzero(mes == m)[0]] for m in mes.unique()}
    out, tmin, per = np.ones(len(d)), d.groupby("date")["tp"].min(), d["date"].dt.to_period("M").to_numpy()
    for mes, a in d0.items():
        izv = tmin.index[(tmin <= a).to_numpy()].to_numpy()  # известные даты на d₀
        k = (d["tp"] <= a).to_numpy()
        zn = k & ok.to_numpy() & d["date"].isin(izv[-okno_znam:]).to_numpy()
        for c in set(y[per == mes]) - {0}:
            ch = k & (y == c) & d["date"].isin(izv[-okno_chisl:]).to_numpy()
            if not ch.any() or not zn.any():
                continue
            num = (d["rv"] / d["E0"])[ch].groupby(d["t"][ch]).mean().mean()
            den = (d["rv"] / d["E0"])[zn].groupby(d["t"][zn]).mean().mean()
            out[(per == mes) & (y == c)] = 1.0 + ch.sum() / (ch.sum() + 30.0) * (num / den - 1.0)
    return out


def m_sloya(d, **kw):
    return PO.sloj_otn(*args(d), **kw)["m"]


@pytest.fixture(scope="module")
def d_rost():
    """Уровень rv/f растёт во времени (1 → 3 с даты 350) во всех строках; ячейка — все строки бумаги 0."""
    return panel(lambda j, t: 1.0 if j < 350 else 3.0, lambda j, t: 1 if t == 0 else 0)


@pytest.fixture(scope="module")
def d_yach():
    """Повышенный rv/f (2,5 вместо 1) только в ячейке — все строки бумаги 0 с даты 100."""
    return panel(lambda j, t: 2.5 if (t == 0 and j >= 100) else 1.0, lambda j, t: 1 if t == 0 else 0)


# ---- известные ответы -----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("uroven", [1.0, 2.0, 5.0])
def test_obshchij_rost_urovnya_mnozhitel_ravnyaetsya_edinice(uroven):
    d = panel(lambda j, t: uroven, lambda j, t: 1 + (t % 3))
    np.testing.assert_allclose(m_sloya(d), 1.0, rtol=0, atol=1e-12)


def test_obshchij_rost_vo_vremeni_mnozhitel_ravnyaetsya_edinice(d_rost):
    m = m_sloya(d_rost)
    np.testing.assert_allclose(m, 1.0, rtol=0, atol=1e-12)
    assert len(np.unique(d_rost["rv"])) == 2  # уровень менялся — вырождения нет


def test_povyshenie_tolko_v_yachejke_ravno_otnosheniyu(d_yach):
    r = PO.sloj_otn(*args(d_yach))
    m, n = r["m"], r["n"]
    i = int(np.flatnonzero((d_yach["t"] == 0).to_numpy() & (d_yach["j"] == 650).to_numpy())[0])
    assert n[i] == 504  # окно 504 даты: все строки ячейки известны (цель следующая), последняя — 649-я
    assert r["chisl"][i] == pytest.approx(2.5) and r["znam"][i] == pytest.approx((2.5 + 3.0) / 4)  # знаменатель — все бумаги, включая бумагу ячейки
    assert m[i] == pytest.approx(1 + 504 / (504 + 30.0) * (2.5 / ((2.5 + 3.0) / 4) - 1))
    np.testing.assert_allclose(m, oracle(d_yach), rtol=1e-12, atol=1e-12)
    assert (m[(d_yach["t"] != 0).to_numpy()] == 1.0).all() and (r["E"] == d_yach["E0"] * m).all()


def test_okno_rovno_504_izvestnym_datam():
    D = pd.bdate_range("2017-01-02", periods=700).to_numpy("datetime64[ns]")
    assert PO.nachalo_okna(D, 600) == D[96] and PO.nachalo_okna(D, 504) == D[0] and PO.nachalo_okna(D, 100) == D[0] and PO.nachalo_okna(D, 0) is None


def test_yachejka_bez_strok_i_ranni_period_edinica():
    d = panel(lambda j, t: 2.0 if t == 0 else 1.0, lambda j, t: (1 if t == 0 and j in (5, 400) else 0) + (2 if t == 1 and j == 650 else 0))
    m = m_sloya(d)
    i2 = int(np.flatnonzero(((d["t"] == 1) & (d["j"] == 650)).to_numpy())[0])
    i1 = int(np.flatnonzero(((d["t"] == 0) & (d["j"] == 5)).to_numpy())[0])
    assert m[i2] == 1.0 and m[i1] == 1.0  # у ячейки 2 на дату оценки известных строк нет; на дату оценки первого месяца известных строк нет вообще
    np.testing.assert_allclose(m, oracle(d), rtol=1e-12, atol=1e-12)


def test_gap_i_vyhodnye_ne_vhodyat_v_otsenku_i_primenenie():
    d = panel(lambda j, t: 2.0 if t == 0 else 1.0, lambda j, t: 1 if t == 0 else 0)
    d.loc[(d["t"] == 1) & (d["j"] % 7 == 3), "gap"] = 1.0
    d.loc[(d["t"] == 2) & (d["j"] % 5 == 2), "ex"] = True
    d.loc[(d["gap"] == 1) | d["ex"], "rv"] *= 50.0  # если бы такие строки входили в знаменатель, множитель сдвинулся бы
    r = PO.sloj_otn(*args(d))
    bad = ((d["gap"] == 1) | d["ex"]).to_numpy()
    np.testing.assert_allclose(r["m"], oracle(d), rtol=1e-12, atol=1e-12)
    assert (r["m"][bad] == 1).all() and (r["yach"][bad] == 0).all()
    d2 = d.assign(gap=0.0, ex=False)
    assert np.abs(PO.sloj_otn(*args(d2))["m"] - r["m"]).max() > 0.01  # без исключений ответ другой


def test_mnozhitel_postoyanen_v_mesyace_i_stroki_tp_bolshe_d0_ne_vliyayut(d_yach):
    d = d_yach
    m = m_sloya(d)
    g = pd.DataFrame(dict(m=m, mes=d["date"].dt.to_period("M"), t=d["t"])).query("t == 0").groupby("mes")["m"].nunique()
    assert (g == 1).all()
    D1 = pd.Timestamp(np.sort(d["date"].unique())[420])
    x = d.copy()
    x.loc[x["tp"] > D1, "rv"] *= 100.0
    ok = (d["date"].dt.to_period("M") == D1.to_period("M")).to_numpy() | (d["date"] <= D1).to_numpy()
    np.testing.assert_array_equal(m_sloya(x)[ok], m[ok])  # множитель месяца D1 и раньше не видит строк с tp > D1
    assert np.abs(m_sloya(x)[~ok] - m[~ok]).max() > 0  # подмена действует после


def test_oso_do_252_dat_mnozhitel_edinica(d_yach):
    d = d_yach
    nk = np.where(d["j"].to_numpy() < 300, 200, 300)
    r = PO.sloj_oso(*args(d), nk)
    full = PO.sloj_obo(*args(d))
    assert (r["m"][nk < 252] == 1).all() and np.array_equal(r["m"][nk >= 252], full["m"][nk >= 252]) and (full["m"][(nk < 252) & (d["t"] == 0).to_numpy() & (d["j"] > 150).to_numpy()] != 1).any()


# ---- мутации --------------------------------------------------------------------------------------------------------------------------------
def test_mutaciya_a_znamenatel_po_vsej_istorii_lovitsya(monkeypatch, d_rost):
    monkeypatch.setattr(PO, "okna", lambda D, nk: (PO.nachalo_okna(D, nk), D[0]))
    assert np.abs(m_sloya(d_rost) - 1).max() > 0.01  # при общем росте уровня множитель обязан остаться 1 — мутация его сдвигает


def test_mutaciya_b_raznye_okna_chislitelya_i_znamenatelya_lovitsya(monkeypatch, d_rost):
    monkeypatch.setattr(PO, "okna", lambda D, nk: (PO.nachalo_okna(D, nk), PO.nachalo_okna(D, nk, 252)))
    assert np.abs(m_sloya(d_rost) - 1).max() > 0.01


def test_mutaciya_v_stroki_tp_bolshe_d0_lovitsya(monkeypatch, d_yach):
    x = d_yach.copy()
    D1 = pd.Timestamp(np.sort(d_yach["date"].unique())[420])
    x.loc[x["tp"] > D1, "rv"] *= 100.0
    ok = (d_yach["date"].dt.to_period("M") == D1.to_period("M")).to_numpy() | (d_yach["date"] <= D1).to_numpy()
    with monkeypatch.context() as mp:
        mp.setattr(PO, "izvestna", lambda tp, d0: np.ones(len(tp), bool))
        assert np.abs(m_sloya(x)[ok] - m_sloya(d_yach)[ok]).max() > 0
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "data_ocenki", lambda D: pd.Series(np.asarray(D, "datetime64[ns]")).groupby(np.asarray(D, "datetime64[ns]").astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]"))
        assert np.abs(m_sloya(x)[ok] - m_sloya(d_yach)[ok]).max() > 0


def test_mutaciya_g_mnozhitel_ne_otnositelnyj_lovitsya(monkeypatch, d_rost):
    monkeypatch.setattr(PO, "otnoshenie", lambda chisl, znam: chisl)
    assert np.abs(m_sloya(d_rost) - 1).max() > 0.01


def test_plohie_vhody_otkaz(d_yach):
    a = list(args(d_yach))
    a[2] = a[2].copy()
    a[2][3] = 0.0
    with pytest.raises(ValueError):
        PO.sloj_otn(*a)
