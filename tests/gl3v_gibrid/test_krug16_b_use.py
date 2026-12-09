"""Круг 16, часть Б (Z28, К19): слои Пу и Осу — усечённая оценка множителя ячейки. Известный ответ «в лоб»: на первую дату месяца d₀ значения rv/Э⁰ известных строк (tp ≤ d₀; без гэпа и выходных сессий) выше квантиля 0,95 по ВСЕМ таким строкам горизонта
заменяются квантилем, дальше — среднее по бумаге, среднее по бумагам, стягивание n/(n + 30); до 252 известных дат множитель Осу — единица; строки гэпа и выходных сессий не тронуты; «прогноз на d не меняется при подмене rv со строк tp > d»;
мутации (а) квантиль по всей выборке, а не по известным на d, (б) усечение не применено (множитель равен исходному), (г) множитель оценён со строками tp > d."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_ps as PPS, pravila_use as U

ND, NT = 300, 6


def sint(seed=0):
    """Панель: шесть бумаг, будни подряд, tp — следующий будень; Э⁰ случайное, rv/Э⁰ — логнормаль с редкими выбросами ×25 (усечение действует); гэп — каждая 11-я строка, выходные — каждая 13-я; ячейки 0–3 по кругу."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=ND + 1)
    d = pd.DataFrame([dict(tid=t, date=cal[j], tp=cal[j + 1], j=j) for t in range(NT) for j in range(ND)])
    d["E0"] = np.exp(rng.normal(np.log(1e-4), 0.3, len(d)))
    r = np.exp(rng.normal(0.1, 0.5, len(d))) * np.where(rng.uniform(size=len(d)) < 0.04, 25.0, 1.0)
    d["rv"] = d["E0"] * r
    d["gap"], d["ex"] = (d["j"] % 11 == 5).astype(float), (d["j"] % 13 == 7)
    d["g2"] = 3e-5 * d["gap"]
    d["E"] = d["E0"] + d["g2"]
    d["yach"] = np.array([0, 1, 2, 3, 0])[(d["j"] + 2 * d["tid"]) % 5]
    return d


def args(d, nk=None):
    a = (d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), d["tid"].to_numpy(), d["E"].to_numpy(float), d["E0"].to_numpy(float), d["yach"].to_numpy(), d["gap"].to_numpy(), d["ex"].to_numpy())
    return a if nk is None else a + (nk,)


def oracle_m(d, trunc=True, q_all=False):
    """Множитель «в лоб»: d₀ — первая дата панели в месяце строки; известные строки — tp ≤ d₀; квантиль — по всем известным не гэп и не выходным строкам любой ячейки (`q_all` — по всей выборке: мутация (а))."""
    mask = ~((d["gap"] == 1) | d["ex"]).to_numpy()
    eff = np.where(mask, d["yach"], 0)
    D = np.sort(d["date"].unique())
    mes = pd.Series(D).dt.to_period("M")
    d0 = {m: D[np.flatnonzero(mes == m)[0]] for m in mes.unique()}
    r, tp = (d["rv"] / d["E0"]).to_numpy(), d["tp"].to_numpy()
    out, q_out = np.ones(len(d)), np.full(len(d), np.nan)
    for i, row in enumerate(d.itertuples()):
        if eff[i] == 0:
            continue
        t0 = d0[pd.Period(row.date, "M")]
        kq = mask & ((tp <= t0) | q_all)
        k = (tp <= t0) & (eff == eff[i])
        if not k.any():
            continue
        q = np.quantile(r[kq], 0.95)
        x = pd.Series(np.minimum(r[k], q) if trunc else r[k]).groupby(d["tid"].to_numpy()[k]).mean()
        out[i], q_out[i] = 1.0 + k.sum() / (k.sum() + 30.0) * (x.mean() - 1.0), q
    return out, q_out


# ---- известный ответ ----------------------------------------------------------------------------------------------------------------------
def test_usechennyj_mnozhitel_v_lob_i_otlichie_ot_ishodnogo():
    d = sint()
    r = U.sloj_pu(*args(d))
    m, q = oracle_m(d)
    np.testing.assert_allclose(r["m"], m, rtol=1e-12)
    np.testing.assert_allclose(r["q"], q, rtol=1e-12, equal_nan=True)
    assert np.abs(r["m"] / r["m0"] - 1).max() > 0.01 and (r["m"] <= r["m0"] + 1e-12).all()  # усечение действует и множитель не растёт (выбросы вверх)
    np.testing.assert_allclose(r["m0"], oracle_m(d, trunc=False)[0], rtol=1e-12)  # «до» — слой В без усечения


def test_kvantil_po_vsem_izvestnym_strokam_a_ne_tolko_yachejki():
    d = sint()
    r = U.sloj_pu(*args(d))
    i = np.flatnonzero((d["j"] == 200).to_numpy() & (r["yach"] > 0))[0]
    mask = ~((d["gap"] == 1) | d["ex"]).to_numpy()
    D = np.sort(d["date"].unique())
    t0 = D[np.flatnonzero(pd.Series(D).dt.to_period("M") == pd.Period(d["date"][i], "M"))[0]]
    x = (d["rv"] / d["E0"]).to_numpy()
    assert r["q"][i] == pytest.approx(np.quantile(x[mask & (d["tp"].to_numpy() <= t0)], 0.95), rel=1e-12)  # все ячейки, включая 0
    k = mask & (d["tp"].to_numpy() <= t0) & (d["yach"].to_numpy() == r["yach"][i])
    assert abs(r["q"][i] - np.quantile(x[k], 0.95)) > 1e-3  # квантиль ячейки был бы другим числом


def test_mnozhitel_postoyanen_v_mesyace_g2_i_vyhodnye_ne_tronuty():
    d = sint()
    r = U.sloj_pu(*args(d))
    g = pd.DataFrame(dict(m=r["m"], mes=d["date"].dt.to_period("M"), y=r["yach"])).query("y > 0").groupby(["mes", "y"])["m"].nunique()
    assert (g == 1).all() and len(g) > 30
    bad = ((d["gap"] == 1) | d["ex"]).to_numpy()
    assert (r["m"][bad] == 1).all() and (r["yach"][bad] == 0).all()
    np.testing.assert_allclose(r["E"], d["E"] * r["m"], rtol=1e-14)
    np.testing.assert_allclose(r["E0"], d["E0"] * r["m"], rtol=1e-14)


def test_osu_do_252_izvestnyh_dat_edinica_i_posle_usechennyj():
    d = sint()
    nk = d["j"].to_numpy()
    r = U.sloj_osu(*args(d, nk))
    pu = U.sloj_pu(*args(d))
    assert (r["m"][nk < 252] == 1.0).all() and (r["m0"][nk < 252] == 1.0).all()
    np.testing.assert_allclose(r["m"][nk >= 252], pu["m"][nk >= 252], rtol=1e-14)
    assert np.abs(r["m"] - 1)[nk >= 252].max() > 0.01


def test_plohie_vhody_otkaz():
    d = sint()
    a = list(args(d))
    a[2] = a[2].copy()
    a[2][3] = 0.0
    with pytest.raises(ValueError):
        U.sloj_pu(*a)


def test_pustaya_yachejka_i_net_izvestnyh_strok_mnozhitel_edinica():
    d = sint()
    d["yach"] = 0
    r = U.sloj_pu(*args(d))
    assert (r["m"] == 1.0).all() and (r["n"] == 0).all()
    d = sint()
    r = U.sloj_pu(*args(d))
    first = (d["j"] < 15).to_numpy()  # до конца первого месяца известных строк нет: tp ≤ первая дата месяца — пусто
    assert (r["m"][first & (d["date"].dt.month == 1).to_numpy()] == 1.0).all()


# ---- утечка и мутации (а), (б), (г) ------------------------------------------------------------------------------------------------------
def podmena(d, k):
    """rv со строк tp > даты номер k ×3,7; Э⁰ со строк date > k ×1,7."""
    x = d.copy()
    x.loc[x["j"] + 1 > k, "rv"] *= 3.7
    m = x["j"] > k
    x.loc[m, "E0"] *= 1.7
    x["E"] = x["E0"] + x["g2"]
    return x


def utechka(d, k=285):
    a = U.sloj_pu(*args(d))
    b = U.sloj_pu(*args(podmena(d, k)))
    ok = (d["j"] <= k).to_numpy()
    return max(float(np.nanmax(np.abs(a[s][ok] - b[s][ok]))) for s in ("E", "E0", "m", "n", "q")), a


@pytest.mark.parametrize("k", [120, 285, 292])
def test_utechka_sintetika_prognoz_na_d_ne_menyaetsya(k):
    d = sint()
    u, a = utechka(d, k)
    ok = (d["j"] <= k).to_numpy()
    assert u == 0.0 and np.abs(a["m"][ok] / a["m0"][ok] - 1).max() > 1e-3  # слой и усечение действуют на проверяемых строках


def test_mutaciya_a_kvantil_po_vsej_vyborke_lovitsya(monkeypatch):
    d = sint()
    with monkeypatch.context() as mp:
        mp.setattr(U, "chislo_dlya_kvantilya", lambda tp_sorted, d0: len(tp_sorted))
        assert utechka(d)[0] > 0  # подмена будущего меняет квантиль, а с ним множитель прошлых строк
        assert np.abs(U.sloj_pu(*args(d))["m"] - oracle_m(d)[0]).max() > 1e-6  # и известный ответ нарушен


def test_mutaciya_b_usechenie_ne_primeneno_mnozhitel_raven_ishodnomu(monkeypatch):
    d = sint()
    with monkeypatch.context() as mp:
        mp.setattr(U, "urezat", lambda r, q: r)
        r = U.sloj_pu(*args(d))
    np.testing.assert_allclose(r["m"], r["m0"], rtol=1e-12)  # мутант — слой Пс без усечения
    assert np.abs(r["m"] - oracle_m(d)[0]).max() > 1e-3  # известный ответ усечения нарушен


def test_mutaciya_g_mnozhitel_so_strokami_tp_bolshe_d(monkeypatch):
    d = sint()
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "data_ocenki", lambda D: pd.Series(np.asarray(D, "datetime64[ns]")).groupby(np.asarray(D, "datetime64[ns]").astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]"))
        assert utechka(d)[0] > 0
