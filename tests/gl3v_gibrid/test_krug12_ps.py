"""Круг 12 (Z19, К15): слой Пс и общий множитель ячейки. Известные ответы: определение скачка (порог 4 включительно, прогноз до дня t), число дат от скачка и ячейки 0 / 1–5 / 6–22, множитель ячейки «в лоб» (среднее по бумагам, n/(n + 30), пересчёт в первый день месяца,
строки гэпа и выходных сессий не входят), «прогноз на d не меняется при подмене rv со строк tp > d и ряда h1 со строк date > d»; мутации (а) скачок дня d + 1 в состоянии строки d, (б) множитель оценён со строками tp > d, (в) скачок по прогнозу, сделанному позже d − 1,
(е) множитель применён к слагаемому g² и к строкам выходных сессий; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_ps as PPS

TICKERS = ("A", "B", "C", "D")


def sint_h1(nd=120, shipy=None, seed=0):
    """Ряд h1 (ticker, date, tp, rv, f): будни подряд, f = 1e-4; rv = f·r, r ∈ (0,8; 1,6); `shipy` — {(бумага, номер tp): r} задаёт отношения rv/f."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=nd + 1)
    rows = []
    for t in TICKERS:
        for j in range(nd):
            r = (shipy or {}).get((t, j + 1), rng.uniform(0.8, 1.6))
            rows.append(dict(ticker=t, date=cal[j], tp=cal[j + 1], rv=1e-4 * r, f=1e-4))
    return pd.DataFrame(rows), cal


def sint_panel(H, seed=1):
    """Строки панели по строкам ряда h1: Э⁰ случайное, rv = Э⁰·ln-норм., гэп каждая 11-я строка бумаги, выходные — каждая 13-я; ячейки случайные 0…3."""
    rng = np.random.default_rng(seed)
    d = H[["ticker", "date", "tp"]].copy().reset_index(drop=True)
    d["E0"] = np.exp(rng.normal(np.log(1e-4), 0.3, len(d)))
    d["rv"] = d["E0"] * np.exp(rng.normal(0.1, 0.5, len(d)))
    j = d.groupby("ticker").cumcount().to_numpy()
    d["gap"], d["ex"] = (j % 11 == 5).astype(float), (j % 13 == 7)
    d["g2"] = 3e-5 * d["gap"]
    d["E"] = d["E0"] + d["g2"]
    d["yach"] = rng.integers(0, 4, len(d))
    return d


def args(d):
    return d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), pd.Categorical(d["ticker"]).codes, d["E"].to_numpy(float), d["E0"].to_numpy(float), d["yach"].to_numpy(), d["gap"].to_numpy(), d["ex"].to_numpy()


def oracle_m(d):
    """Множитель «в лоб» на строку: d₀ — первая дата панели в месяце строки; известные строки — tp ≤ d₀, та же ячейка, не гэп и не выходные; по бумагам среднее rv/Э⁰, среднее по бумагам с известными строками, 1 + n/(n + 30)(среднее − 1)."""
    eff = np.where(~((d["gap"] == 1) | d["ex"]), d["yach"], 0).astype(int)
    D = np.sort(d["date"].unique())
    mes = pd.Series(D).dt.to_period("M")
    d0 = {m: D[np.flatnonzero(mes == m)[0]] for m in mes.unique()}
    out = np.ones(len(d))
    for i, r in enumerate(d.itertuples()):
        if eff[i] == 0:
            continue
        t0 = d0[pd.Period(r.date, "M")]
        k = (d["tp"].to_numpy() <= t0) & (eff == eff[i])
        if not k.any():
            continue
        q = (d["rv"] / d["E0"])[k].groupby(d["ticker"][k]).mean()
        out[i] = 1.0 + k.sum() / (k.sum() + 30.0) * (q.mean() - 1.0)
    return out


# ---- определение скачка и состояние ------------------------------------------------------------------------------------------------------------
def test_skachok_porog_4_vklyuchitelno_i_znanie_do_dnya_t():
    H, cal = sint_h1(shipy={("A", 10): 4.0, ("A", 20): 3.999, ("A", 30): 5.0, ("B", 15): 10.0})
    s = PPS.skachki(H)
    assert PPS.POROG == 4.0
    got = {(r.ticker, r.t) for r in s.itertuples()}
    assert got == {("A", cal[10]), ("A", cal[30]), ("B", cal[15])}  # t — дата цели (tp) строки h1; 3,999 — не скачок


def test_chislo_dat_ot_poslednego_skachka_i_yacheiki():
    H, cal = sint_h1(shipy={("A", 10): 4.0, ("A", 30): 5.0, ("B", 15): 10.0})
    sk, cb = PPS.skachki(H), PPS.kalendari(H)
    df = H[["ticker", "date"]].reset_index(drop=True)
    k = PPS.chislo_dat(df["ticker"], df["date"], sk, cb)
    j = df.groupby("ticker").cumcount().to_numpy()
    for t, spikes in (("A", (10, 30)), ("B", (15,)), ("C", ())):
        m = (df["ticker"] == t).to_numpy()
        want = []
        for j_ in j[m]:
            prev = [s for s in spikes if s <= j_]
            want.append(j_ - prev[-1] if prev else -1)
        np.testing.assert_array_equal(k[m], want)  # в день скачка (дата строки = t) k = 0
    np.testing.assert_array_equal(PPS.yach_ps([-1, 0, 1, 5, 6, 22, 23, 100]), [0, 1, 2, 2, 3, 3, 0, 0])


def test_kontrol_sdvig_250_tsiklicheskiy():
    H, cal = sint_h1(nd=300, shipy={("A", 10): 6.0})
    sk, cb = PPS.skachki(H), PPS.kalendari(H)
    df = H[H["ticker"] == "A"][["ticker", "date"]].reset_index(drop=True)
    k = PPS.chislo_dat(df["ticker"], df["date"], sk, cb, PPS.SDVIG_KONTROL)
    assert PPS.SDVIG_KONTROL == 250 and (k[:260] == -1).all() and k[260] == 0 and k[261] == 1  # tp = cal[10] → место 10 + 250


def test_ryad_h1_polnoe_nesovpadenie_kalendarya_otkaz():
    H, _ = sint_h1()
    sk, cb = PPS.skachki(H), PPS.kalendari(H)
    with pytest.raises(ValueError, match="календар"):
        PPS.chislo_dat(["A"], [pd.Timestamp("2018-01-06")], sk, cb)  # суббота не из календаря ряда h1
    H.loc[0, "rv"] = 0.0
    with pytest.raises(ValueError, match="> 0"):
        PPS.skachki(H)


# ---- множитель ячейки --------------------------------------------------------------------------------------------------------------------------
def test_mnozhitel_v_lob_i_stroki_gepa_i_vyhodnyh_ne_menyayutsya():
    d = sint_panel(sint_h1()[0])
    r = PPS.sloj_yacheek(*args(d))
    np.testing.assert_allclose(r["m"], oracle_m(d), rtol=1e-12)
    assert np.abs(r["m"] - 1).max() > 0.01 and (r["n"] > 0).any()  # слой не вырожден
    np.testing.assert_allclose(r["E"], d["E"] * r["m"], rtol=1e-14)
    np.testing.assert_allclose(r["E0"], d["E0"] * r["m"], rtol=1e-14)
    bad = ((d["gap"] == 1) | d["ex"]).to_numpy()
    assert (r["m"][bad] == 1).all() and (r["E"][bad] == d["E"].to_numpy()[bad]).all()  # g² и ячейки выходных сессий не тронуты
    assert (r["yach"][bad] == 0).all()


def test_mnozhitel_postoyanen_v_mesyace_i_ryad_E_na_gepe_s_g2():
    d = sint_panel(sint_h1()[0])
    r = PPS.sloj_yacheek(*args(d))
    g = pd.DataFrame(dict(m=r["m"], mes=d["date"].dt.to_period("M"), y=r["yach"])).query("y > 0").groupby(["mes", "y"])["m"].nunique()
    assert (g == 1).all()
    gap = (d["gap"] == 1).to_numpy()
    assert gap.any()
    np.testing.assert_allclose((r["E"] - r["E0"])[gap], d["g2"].to_numpy()[gap], rtol=1e-9)  # слагаемое g² выходит неизменным


def test_mutaciya_e_mnozhitel_na_g2_i_vyhodnye_lovitsya(monkeypatch):
    d = sint_panel(sint_h1()[0])
    bad = ((d["gap"] == 1) | d["ex"]).to_numpy()
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "maska_primeneniya", lambda gap, ex: np.ones(len(gap), bool))
        r = PPS.sloj_yacheek(*args(d))
    assert np.abs(r["m"][bad] - 1).max() > 1e-3 and np.abs(r["m"] - oracle_m(d)).max() > 1e-3  # мутант отличается от «в лоб» и трогает g² и выходные


def test_plohie_vhody_otkaz():
    d = sint_panel(sint_h1()[0])
    a = list(args(d))
    a[2] = a[2].copy()
    a[2][3] = 0.0
    with pytest.raises(ValueError):
        PPS.sloj_yacheek(*a)
    with pytest.raises(ValueError, match="пуст"):
        PPS.sloj_yacheek(*(np.array([], dtype=x.dtype) for x in args(d)))


# ---- утечка и мутации (а), (б), (в) ------------------------------------------------------------------------------------------------------------
def podmena(d, H, dt):
    """rv со строк tp > d ×3,7 (панель и ряд h1); f ряда h1 и Э⁰ со строк date > d ×1,7."""
    x, h = d.copy(), H.copy()
    x.loc[x["tp"] > dt, "rv"] *= 3.7
    h.loc[h["tp"] > dt, "rv"] *= 3.7
    h.loc[h["date"] > dt, "f"] *= 1.7
    m = x["date"] > dt
    x.loc[m, "E0"] *= 1.7
    x.loc[m, "E"] = x.loc[m, "E0"] + x.loc[m, "g2"]
    return x, h


def seria(d, H):
    """Цепочка: ячейка Пс по состоянию на строке (`chislo_dat` → `yach_ps`) и множитель ячейки."""
    d = d.copy()
    d["yach"] = PPS.yach_ps(PPS.chislo_dat(d["ticker"], d["date"], PPS.skachki(H), PPS.kalendari(H)))
    return PPS.sloj_yacheek(*args(d))


def utechka(d, H, daty):
    a, out = seria(d, H), 0.0
    for dt in daty:
        dt = pd.Timestamp(dt)
        x, h = podmena(d, H, dt)
        b = seria(x, h)
        ok = (d["date"] <= dt).to_numpy()
        out = max(out, *(float(np.abs(a[k][ok] - b[k][ok]).max()) for k in ("E", "E0", "m", "n", "yach")))
    return out


DATY = ("2018-02-20", "2018-03-14", "2018-04-10")


def sint_s_vspleskami():
    H, cal = sint_h1(nd=120, shipy={(t, j): 6.0 for t in TICKERS for j in (15, 33, 50, 70, 95)})
    return sint_panel(H), H


def test_utechka_sintetika():
    d, H = sint_s_vspleskami()
    a = seria(d, H)
    assert (a["yach"] > 0).any() and np.abs(a["m"] - 1).max() > 0.01  # состояния и множитель действуют
    assert utechka(d, H, DATY) == 0.0
    x, h = podmena(d, H, pd.Timestamp("2018-03-14"))
    assert len(PPS.skachki(h)) != len(PPS.skachki(H))  # подмена меняет набор скачков: проверка не вхолостую


def test_mutaciya_a_skachok_dnya_d_plyus_1_v_sostoyanii_stroki_d(monkeypatch):
    d, H = sint_s_vspleskami()
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "granica_izvestnosti", lambda poz: poz + 1)
        assert utechka(d, H, DATY) > 0


def test_mutaciya_b_mnozhitel_so_strokami_tp_bolshe_d(monkeypatch):
    d, H = sint_s_vspleskami()
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "data_ocenki", lambda D: pd.Series(np.asarray(D, "datetime64[ns]")).groupby(np.asarray(D, "datetime64[ns]").astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]"))
        assert utechka(d, H, DATY) > 0


def test_mutaciya_v_prognoz_togo_zhe_dnya_ne_to_chto_h1_do_dnya_t():
    H, cal = sint_h1(shipy={("A", 10): 4.0, ("A", 30): 5.0})
    H = H.sort_values(["ticker", "date"])
    H.loc[(H["ticker"] == "A") & (H["tp"] == cal[10]), "f"] = 1e-4  # прогноз, сделанный до дня t
    H.loc[(H["ticker"] == "A") & (H["date"] == cal[10]), "f"] = 5e-4  # прогноз, сделанный в день t (его строка h1 — tp = t + 1)
    assert {(r.ticker, r.t) for r in PPS.skachki(H).itertuples() if r.ticker == "A"} == {("A", cal[10]), ("A", cal[30])}
    mut = PPS.skachki(H, sdvig_f=1)  # f строки на дату позже
    assert ("A", cal[10]) not in {(r.ticker, r.t) for r in mut.itertuples()}  # мутант теряет скачок: известный ответ нарушен
