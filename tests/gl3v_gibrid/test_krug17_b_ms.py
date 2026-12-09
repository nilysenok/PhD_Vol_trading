"""Круг 17, часть Б (Z33, К20): слой Мс (`pravila_ms`). Известные ответы на синтетике: ячейка (день вступления = tp; дата известна, если d строго позже объявления; день без торгов — строк нет; контроль — на 5 сессий вперёд; граница 09.03.2022),
множитель «в лоб» (среднее по бумагам rv/Э⁰ по известным строкам ячейки tp ≤ d₀ первой даты месяца, n/(n + 30), строки гэпа и выходных сессий не входят), нейтральность без событий, прогноз на d не меняется при подмене rv со строк tp > d и дат пересмотров с объявлением ≥ d.
Мутации: (в) Мс известен в день объявления; (г) множитель оценён со строками tp > d (`pravila_ps.data_ocenki`); (д) Мс действует после 09.03.2022; (е) контроль совпадает со слоем (сдвиг не применён)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_ms as PM, pravila_ps as PPS

TICKERS = tuple("ABCDEFG")
ND, H = 300, 5
T = pd.Timestamp


def kal(start="2018-01-02", n=ND + 40):
    return pd.bdate_range(start, periods=n)


def sob_df(cal, ev) -> pd.DataFrame:
    """Пересмотры: ev — список (номер даты объявления, номер даты вступления) по календарю `cal`."""
    return pd.DataFrame([dict(peresmotr=f"e{i}", data_obyavleniya=cal[a], data_vstupleniya=cal[x]) for i, (a, x) in enumerate(ev)])


# ---- ячейка -------------------------------------------------------------------------------------------------------------------------------------------
def stroki_odnoj_bumagi(cal, gor=25):
    """Все строки (d, tp) с горизонтами 1…gor сессий — чтобы проверить известность по каждому дню объявления."""
    r = [(cal[j], cal[j + h]) for j in range(len(cal) - gor) for h in range(1, gor + 1)]
    return np.array([a for a, _ in r], "datetime64[ns]"), np.array([b for _, b in r], "datetime64[ns]")


def proverit_yacheiku():
    """Известный ответ: ячейка 1 — tp = день вступления и d строго позже объявления; контроль — tp на 5 сессий позже дня вступления."""
    cal = kal()
    sob = sob_df(cal, [(40, 60)])
    d, tp = stroki_odnoj_bumagi(cal)
    y = PM.yach_ms(d, tp, sob, cal)
    ozhid = (tp == np.datetime64(cal[60], "ns")) & (d > np.datetime64(cal[40], "ns"))
    np.testing.assert_array_equal(y, ozhid.astype(int))
    assert not y[(tp == np.datetime64(cal[60], "ns")) & (d == np.datetime64(cal[40], "ns"))].any()  # в день объявления дата ещё не известна
    assert y[(tp == np.datetime64(cal[60], "ns")) & (d == np.datetime64(cal[41], "ns"))].all()  # со следующего дня — известна
    yk = PM.yach_ms(d, tp, sob, cal, PM.SDVIG_KONTROL)
    np.testing.assert_array_equal(yk, ((tp == np.datetime64(cal[65], "ns")) & (d > np.datetime64(cal[40], "ns"))).astype(int))
    assert (y != yk).any() and (y * yk == 0).all()  # контроль — другой день


def test_yacheika_izvestnyj_otvet():
    proverit_yacheiku()


def test_mutaciya_v_izvestno_v_den_ob_javleniya_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(PM, "izvestno", lambda obyav, d: np.asarray(d, "datetime64[ns]") >= np.asarray(obyav, "datetime64[ns]"))
        with pytest.raises(AssertionError):
            proverit_yacheiku()


def test_den_bez_torgov_strok_ne_imeet_i_na_sosednij_den_ne_perenositsya():
    cal = kal()
    subbota = T(cal[60]) + pd.Timedelta(days=(5 - T(cal[60]).weekday()) % 7)  # ближайшая суббота после cal[60]
    assert subbota not in cal
    sob = pd.DataFrame([dict(peresmotr="e", data_obyavleniya=cal[40], data_vstupleniya=subbota)])
    d, tp = stroki_odnoj_bumagi(cal)
    assert not PM.yach_ms(d, tp, sob, cal).any() and not PM.yach_ms(d, tp, sob, cal, PM.SDVIG_KONTROL).any()  # ни слой, ни контроль


def proverit_granicu():
    """Известный ответ: событие со вступлением позже 09.03.2022 в ячейку не входит; до границы включительно — входит."""
    cal = kal("2022-02-01", 160)
    i9 = int(np.searchsorted(cal, T("2022-03-09")))
    sob = pd.DataFrame([dict(peresmotr="до", data_obyavleniya=cal[5], data_vstupleniya=cal[i9]), dict(peresmotr="после", data_obyavleniya=cal[40], data_vstupleniya=T("2022-05-31"))])
    d, tp = stroki_odnoj_bumagi(cal)
    y = PM.yach_ms(d, tp, sob, cal)
    assert (tp[y > 0] == np.datetime64(cal[i9], "ns")).all() and (y > 0).any()  # только день 09.03.2022
    assert not y[tp == np.datetime64("2022-05-31", "ns")].any()


def test_granica_deystviya_09_03_2022():
    proverit_granicu()


def test_mutaciya_d_deystvuet_posle_09_03_2022_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(PM, "granica_deystviya", lambda: pd.Timestamp.max)
        with pytest.raises(AssertionError):
            proverit_granicu()


def test_mutaciya_e_kontrol_sovpadaet_so_sloem_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(PM, "SDVIG_KONTROL", 0)
        with pytest.raises(AssertionError):
            proverit_yacheiku()


def test_zagruzit_tolko_podtverzhdennye_stroki_do_03_02_2026(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("peresmotr,vid,data_obyavleniya,data_vstupleniya,ist1,ist2,podtv,primechanie\n2019-05,a,2019-05-13,2019-05-28,u,u,1,\n2019-08,a,2019-08-07,2019-08-27,u,u,0,\n2026-02,a,2026-02-10,2026-02-27,u,u,1,\n")
    e = PM.zagruzit(f)
    assert list(e["peresmotr"]) == ["2019-05"]  # строка без подтверждения и позже 03.02.2026 не читаются
    r = PM.zagruzit()
    assert len(r) == 29 and r["data_vstupleniya"].max() == T("2022-02-28") and r["data_vstupleniya"].is_monotonic_increasing


# ---- множитель ----------------------------------------------------------------------------------------------------------------------------------------
def sint_panel(seed=1):
    """Будни подряд, tp — через H сессий; Э⁰ случайное, rv выше в ячейке Мс; гэп каждая 11-я строка бумаги, выходные — каждая 13-я."""
    rng = np.random.default_rng(seed)
    cal = kal()
    sob = sob_df(cal, [(30, 52), (95, 118), (160, 182), (215, 240)])
    rows = [dict(ticker=t, date=cal[j], tp=cal[j + H], j=j) for t in TICKERS for j in range(ND)]
    d = pd.DataFrame(rows)
    d["yach"] = PM.yach_ms(d["date"], d["tp"], sob, cal)
    d["E0"] = np.exp(rng.normal(np.log(1e-4), 0.3, len(d)))
    d["rv"] = d["E0"] * np.exp(rng.normal(0.1, 0.5, len(d)) + 0.5 * d["yach"])
    d["gap"], d["ex"] = (d["j"] % 11 == 5).astype(float), (d["j"] % 13 == 7)
    d["g2"] = 3e-5 * d["gap"]
    d["E"] = d["E0"] + d["g2"]
    return d, cal, sob


def args(d, yach=None):
    return (d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), pd.Categorical(d["ticker"]).codes, d["E"].to_numpy(float), d["E0"].to_numpy(float),
            d["yach"].to_numpy() if yach is None else yach, d["gap"].to_numpy(), d["ex"].to_numpy())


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


def test_mnozhitel_v_lob_gep_i_vyhodnye_ne_menyayutsya():
    d, cal, sob = sint_panel()
    r = PM.sloj_ms(*args(d))
    np.testing.assert_allclose(r["m"], oracle_m(d, d["yach"].to_numpy()), rtol=1e-12)
    assert np.abs(r["m"] - 1).max() > 0.1 and (r["m"] != 1).sum() > 10  # слой не вырожден
    np.testing.assert_allclose(r["E"], d["E"] * r["m"], rtol=1e-14)
    np.testing.assert_allclose(r["E0"], d["E0"] * r["m"], rtol=1e-14)
    bad = ((d["gap"] == 1) | d["ex"]).to_numpy()
    assert (r["m"][bad] == 1).all() and (r["m"][d["yach"].to_numpy() == 0] == 1).all()


def test_pervoe_sobytie_bez_izvestnyh_strok_mnozhitel_edinica_i_postoyanstvo_v_mesyace():
    d, cal, sob = sint_panel()
    r = PM.sloj_ms(*args(d))
    pervoe = (d["yach"].to_numpy() > 0) & (d["tp"].to_numpy() == np.datetime64(cal[52], "ns")) & (d["gap"].to_numpy() == 0) & ~d["ex"].to_numpy()
    assert pervoe.any() and (r["m"][pervoe] == 1.0).all() and (r["n"][pervoe] == 0).all()  # известных строк ячейки ещё нет
    g = pd.DataFrame(dict(m=r["m"], mes=d["date"].dt.to_period("M"), y=r["yach"])).query("y > 0").groupby("mes")["m"].nunique()
    assert (g == 1).all() and len(g) >= 3


def test_bez_sobytij_sloj_nejtralen():
    d, cal, sob = sint_panel()
    z = PM.sloj_ms(*args(d, PM.yach_ms(d["date"], d["tp"], sob.iloc[0:0], cal)))
    assert (z["m"] == 1.0).all() and (z["n"] == 0).all() and (z["E"] == d["E"].to_numpy()).all()


# ---- утечка и мутация (г) ----------------------------------------------------------------------------------------------------------------------------
def podmena(d, sob, cal, k):
    """rv со строк tp > даты номер k ×3,7; пересмотры с объявлением ≥ даты k — вступление на 3 сессии позже; Э⁰ со строк date > k ×1,7; признаки пересчитаны."""
    x, s = d.copy(), sob.copy()
    x.loc[x["tp"] > cal[k], "rv"] *= 3.7
    m = x["date"] > cal[k]
    x.loc[m, "E0"] *= 1.7
    x["E"] = x["E0"] + x["g2"]
    pozzhe = s["data_obyavleniya"] >= cal[k]
    s.loc[pozzhe, "data_vstupleniya"] = [cal[int(np.searchsorted(cal, v)) + 3] for v in s.loc[pozzhe, "data_vstupleniya"]]
    x["yach"] = PM.yach_ms(x["date"], x["tp"], s, cal)
    return x


def utechka(d, sob, cal, k):
    a = PM.sloj_ms(*args(d))
    x = podmena(d, sob, cal, k)
    b = PM.sloj_ms(*args(x))
    ok = (d["date"] <= cal[k]).to_numpy()
    return max(float(np.abs(a[s][ok] - b[s][ok]).max()) for s in ("E", "E0", "m", "n", "yach")), a, b


@pytest.mark.parametrize("k", [118, 185, 196])
def test_utechka_sintetika_prognoz_na_d_ne_menyaetsya(k):
    d, cal, sob = sint_panel()
    u, a, b = utechka(d, sob, cal, k)
    ok = (d["date"] <= cal[k]).to_numpy()
    assert u == 0.0 and np.abs(a["m"][ok] - 1).max() > 0.01  # слой действует на проверяемых строках


def test_mutaciya_g_mnozhitel_so_strokami_tp_bolshe_d_lovitsya(monkeypatch):
    d, cal, sob = sint_panel()
    k = 180  # 11.09.2018: вступление события 3 — 13.09.2018 (номер 182, тот же месяц); строки ячейки с date ≤ d есть (tp = 182 при date = 177), их tp > d
    assert utechka(d, sob, cal, k)[0] == 0.0
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "data_ocenki", lambda D: pd.Series(np.asarray(D, "datetime64[ns]")).groupby(np.asarray(D, "datetime64[ns]").astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]"))
        assert utechka(d, sob, cal, k)[0] > 0  # оценка строки месяца видит строки конца месяца (tp > d)
