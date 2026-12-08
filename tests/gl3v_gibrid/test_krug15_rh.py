"""Круг 15 (Z25, К18): слой Рх — хвостовое расхождение компонент. Известные ответы: τ — квантиль 95 % s² строк строго прошлых дат (по строкам), множитель exp(γ·max(0, s² − τ)) к Э⁰, Э — на то же отношение (g² не трогается), до 252 известных дат слой не действует,
γ на сетке 0…3 шаг 0,25 (до 126 известных дат γ = 0), оценка γ находит настоящую γ на известном ряде, контроль — s² сдвинут на 250 строк внутри бумаги, τ пересчитан;
«прогноз на d не меняется при подмене rv со строк tp > d и s², Э⁰ со строк date > d»; мутации (в) порог по всей выборке (или с датой d), (е) слой на ансамбле с g²."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import hvost as HV, pravila_rh as RH

TICKERS = ("A", "B", "C")
ND, AKT = 430, 252


def sint(seed=0, gamma0=1.0):
    """Лента (по бумаге и дате): будни, tp — следующий будень (число известных дат на дату j равно j); s² — логнормальное; гэп каждая 11-я строка (g² = 3e-5); rv = Э⁰·exp(γ0·max(0, s² − τ_oracle))·шум."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=ND + 1)
    rows = [dict(ticker=t, date=cal[j], tp=cal[j + 1], j=j, E0=float(np.exp(rng.normal(np.log(1e-4), 0.2))), s2=float(np.exp(rng.normal(np.log(0.3), 0.8))), gap=float(j % 11 == 5), eps=float(rng.normal(0, 0.3))) for t in TICKERS for j in range(ND)]
    d = pd.DataFrame(rows)
    d["g2"] = 3e-5 * d["gap"]
    d["E"] = d["E0"] + d["g2"]
    d["rv"] = d["E0"] * np.exp(gamma0 * oracle(d)[1] + d["eps"])
    return d


def args(d, s2=None):
    return d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), pd.Categorical(d["ticker"]).codes, d["E"].to_numpy(float), d["E0"].to_numpy(float), (d["s2"].to_numpy(float) if s2 is None else s2)


def oracle(d, sdvig=0):
    """Рх «в лоб»: τ — np.quantile(s² строк с датой < j, 0,95); u = max(0, s² − τ) при j ≥ 252 (известных дат j); возвращает (τ, u) по строкам."""
    s = d["s2"].to_numpy(float).copy()
    if sdvig:
        for t in TICKERS:
            m = (d["ticker"] == t).to_numpy()
            s[m] = np.roll(s[m], sdvig)
    j, tau, u = d["j"].to_numpy(), np.full(len(d), np.nan), np.zeros(len(d))
    for i, k in enumerate(j):
        if (j < k).any():
            tau[i] = np.quantile(s[j < k], 0.95)
            u[i] = max(0.0, s[i] - tau[i]) if k >= AKT else 0.0
    return tau, u


def test_rh_v_lob_tau_u_i_mnozhitel_k_e0_g2_ne_trogaetsya():
    d = sint()
    r = RH.sloj_rh(*args(d), gamma=np.full(ND, 1.0))
    tau, u = oracle(d)
    np.testing.assert_allclose(r["tau"], tau, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(r["u"], u, rtol=1e-11, atol=1e-14)
    assert (r["u"] > 0).sum() > 10 and (r["u"][d["j"] < AKT] == 0).all()  # слой действует; до 252 известных дат — нет
    np.testing.assert_allclose(r["E0"], d["E0"] * np.exp(u), rtol=1e-13)
    np.testing.assert_allclose(r["E"], d["E"] * np.exp(u), rtol=1e-13)  # Э — на то же отношение: слагаемое g² не трогается (Э* = Э·Э⁰*/Э⁰ = Э⁰* + g²·отношение — но g² в Э масштабируется как у Э⁰ → проверка отношения)
    assert (r["E0"] >= d["E0"]).all() and (r["E0"][r["u"] == 0] == d["E0"].to_numpy()[r["u"] == 0]).all()  # только вверх; ниже порога — без изменений


def test_rh_ocenka_gamma_nahodit_nastoyashchuyu_i_do_126_dat_gamma_nol():
    d = sint(gamma0=1.0)
    r = RH.sloj_rh(*args(d))
    g = r["gamma"]
    assert (g[:126] == 0).all() and set(np.unique(g)) <= set(RH.GAMMA) and 0.5 <= g[-1] <= 1.75  # настоящая γ = 1: оценка на последнем месяце рядом
    nol = RH.sloj_rh(*args(sint(gamma0=0.0)))["gamma"]
    assert nol[-1] <= 0.5  # без зависимости γ около нуля


def test_rh_kontrol_sdvig_250_strok_i_tau_po_sdvinutomu_ryadu():
    d = sint()
    r = RH.sloj_rh(*args(d), sdvig=RH.SDVIG_KONTROL, gamma=np.full(ND, 1.0))
    tau, u = oracle(d, 250)
    assert RH.SDVIG_KONTROL == 250
    np.testing.assert_allclose(r["u"], u, rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(r["tau"], tau, rtol=1e-12, equal_nan=True)
    assert np.abs(r["u"] - RH.sloj_rh(*args(d), gamma=np.full(ND, 1.0))["u"]).max() > 1e-3


def test_rh_plohie_vhody_otkaz():
    d = sint()
    a = list(args(d))
    a[2] = a[2].copy()
    a[2][3] = 0.0
    with pytest.raises(ValueError):
        RH.sloj_rh(*a)


# ---- утечка и мутации (в), (е) ---------------------------------------------------------------------------------------------------------------
def podmena(d, k):
    """rv со строк tp > даты номер k ×3,7; s² и Э⁰ со строк date > k заменены (s² ×3 + 0,01; Э⁰ ×1,7)."""
    x = d.copy()
    x.loc[x["j"] + 1 > k, "rv"] *= 3.7
    m = x["j"] > k
    x.loc[m, "s2"] = x.loc[m, "s2"] * 3.0 + 0.01
    x.loc[m, "E0"] *= 1.7
    x["E"] = x["E0"] + x["g2"]
    return x


def dmax(a, b):
    return float(np.max(np.where(np.isnan(a) & np.isnan(b), 0.0, np.nan_to_num(np.abs(a - b), nan=np.inf))))


def utechka(d, k=300, **kw):
    a, b = RH.sloj_rh(*args(d), **kw), RH.sloj_rh(*args(podmena(d, k)), **kw)
    ok = (d["j"] <= k).to_numpy()
    return max(dmax(a[s][ok], b[s][ok]) for s in ("E", "E0", "u", "tau", "gamma_row")), a, b


@pytest.mark.parametrize("kw", [dict(), dict(gamma=np.full(ND, 1.0))], ids=["ocenka", "prinud"])
def test_utechka_sintetika_prognoz_na_d_ne_menyaetsya(kw):
    d = sint()
    u, a, b = utechka(d, **kw)
    ok = (d["j"] <= 300).to_numpy()
    assert u == 0.0 and (a["u"][ok] > 0).any()  # слой действует на проверяемых строках
    assert np.abs(a["u"][~ok] - b["u"][~ok]).max() > 1e-3  # после d подмена результат меняет


@pytest.mark.parametrize("side", ["right", "vsya"])
def test_mutaciya_v_porog_po_vsej_vyborke_ili_s_datoj_d_lovitsya(monkeypatch, side):
    d = sint()
    tau, u = oracle(d)
    with monkeypatch.context() as mp:
        mp.setattr(HV, "konec_proshlogo", (lambda ds, T: np.searchsorted(ds, np.arange(T), side="right")) if side == "right" else (lambda ds, T: np.full(T, len(ds))))
        uu, a, _ = utechka(d, gamma=np.full(ND, 1.0))
    assert np.abs(a["u"] - u).max() > 1e-4  # известный ответ нарушен
    assert side == "right" or uu > 0  # по всей выборке — утечка из будущего


def test_mutaciya_e_rh_na_ansamble_s_g2_lovitsya(monkeypatch):
    d = sint()
    tau, u = oracle(d)
    with monkeypatch.context() as mp:
        mp.setattr(RH, "vhod_rh", lambda E, E0: E)
        r = RH.sloj_rh(*args(d), gamma=np.full(ND, 1.0))
    gap = (d["gap"] == 1).to_numpy()
    assert np.abs(r["E0"][gap] - (d["E0"] * np.exp(u)).to_numpy()[gap]).max() > 1e-6  # Э⁰* несёт g²
