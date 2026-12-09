"""Круг 18, часть Б (Z37, К21): слой Нк (`pravila_nk`). Известные ответы: F1 — только столбцы `f_h1_*` (h1 — слой пуст), оценка β при постоянном отношении rv/f = exp(β·s) восстанавливается, до 252 известных дат множитель 1,
независимый пересчёт «в лоб» (s̄ — среднее по строкам date ≤ d, β по известным строкам tp ≤ d₀ первой даты месяца, ничья — ближайшее к 0), контроль (s сдвинут на 250 строк внутри бумаги, β настоящая), g² не масштабируется (`primenit`);
мутации: (а) β оценена со строками tp > d, (б) s̄ по всей выборке — ловятся известным ответом «прогноз на d не меняется при подмене rv с tp > d и s с date > d»."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_kr as PK, pravila_l as PL, pravila_nk as PN

TICKERS = tuple("ABCD")
ND = 420


def sint(beta0=0.5, seed=1, amp=0.3):
    """Будни подряд, tp — следующий день; s = ±amp по чётности даты (общий для бумаг, среднее ≈ 0); Э = Э⁰ случайное; rv = Э·exp(β0·s) (постоянное отношение)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2017-01-02", periods=ND + 1)
    d = pd.DataFrame([dict(ticker=t, date=cal[j], tp=cal[j + 1], j=j) for t in TICKERS for j in range(ND)])
    d["E0"] = np.exp(rng.normal(np.log(1e-4), 0.3, len(d)))
    d["s"] = amp * (-1.0) ** d["j"]
    d["lnF1"] = np.log(d["E0"]) + d["s"]
    d["rv"] = d["E0"] * np.exp(beta0 * d["s"])
    return d


def args(d, lnF1=None, rv=None):
    return (d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), (d["rv"] if rv is None else rv).to_numpy(float), pd.Categorical(d["ticker"]).codes,
            d["E0"].to_numpy(float), d["E0"].to_numpy(float), (d["lnF1"] if lnF1 is None else lnF1).to_numpy(float))


def oracle_beta(d, setka=PN.BETA):
    """Независимый пересчёт: u = s − среднее s по строкам date ≤ d; β на первую дату месяца — минимум суммы потерь по строкам tp ≤ d₀, если известных дат ≥ 252; ничья — ближайшее к 0."""
    s = (d["lnF1"] - np.log(d["E0"])).to_numpy()
    D = np.sort(d["date"].unique())
    sbar = {x: s[(d["date"] <= x).to_numpy()].mean() for x in D}
    u = s - d["date"].map(sbar).to_numpy()
    tmin = np.sort(d.groupby("date")["tp"].min().to_numpy())
    out, mes = {}, pd.Series(D).dt.to_period("M")
    for m in mes.unique():
        d0 = D[np.flatnonzero(mes == m)[0]]
        k = (d["tp"] <= d0).to_numpy()
        nk = int((tmin <= d0).sum())
        if not k.any() or nk < 252:
            out[d0] = 0.0
            continue
        L = [float((d["rv"][k] / (d["E0"][k] * np.exp(b * u[k])) + np.log(d["E0"][k] * np.exp(b * u[k]))).sum()) for b in setka]
        out[d0] = float(setka[min(range(len(setka)), key=lambda i: (L[i], abs(setka[i])))])
    first = {m: D[np.flatnonzero(mes == m)[0]] for m in mes.unique()}
    return np.array([out[first[m]] for m in mes]), u


def test_f1_tolko_stolbcy_h1_i_geometricheskoe_srednee():
    cols = ["f_harj", "f_h1_harj", "f_h1_xgb", "f_h5_harj", "f_h5_lgbm", "f_h1_xgb_opora"]
    assert PN.stolbcy_f1(cols) == ["f_h1_harj", "f_h1_xgb", "f_h1_xgb_opora"]  # ряды f_h5_* (горизонт длиннее) не входят
    df = pd.DataFrame({"f_h1_harj": [1e-4, 2e-4], "f_h1_xgb": [4e-4, 2e-4], "f_h1_xgb_opora": [1e-3, 2e-4], "f_h5_harj": [9.0, 9.0]})
    np.testing.assert_allclose(PN.ln_f1(df, list(df.columns)), [np.log(1e-4 * 4e-4 * 1e-3) / 3, np.log(2e-4)], rtol=1e-14)
    assert PN.ln_f1(df, ["f_harj", "f_h5_harj"]) is None  # нет рядов h1 — слой пуст
    with pytest.raises(ValueError):
        PN.ln_f1(df.assign(f_h1_harj=[-1.0, 1e-4]), list(df.columns))


@pytest.mark.parametrize("beta0", [0.3, 0.7, 1.0])
def test_beta_vosstanavlivaetsya_pri_postoyannom_otnoshenii(beta0):
    d = sint(beta0)
    L = PN.sloj_nk(*args(d))
    t = L["tab"]
    assert (t["nk"] >= 252).any() and (t["nk"] < 252).any()
    np.testing.assert_array_equal(t["param"].to_numpy(), np.where(t["nk"] >= 252, beta0, 0.0))  # до 252 известных дат — 0, затем настоящее значение
    assert (L["m"][d["j"].to_numpy() < 200] == 1.0).all()  # множитель 1 до накопления


def test_beta_ravna_nulyu_esli_otnosheniya_net():
    d = sint(0.0)
    assert (PN.sloj_nk(*args(d))["beta"] == 0.0).all()


def test_nk_v_lob_na_sluchajnyh_dannyh():
    rng = np.random.default_rng(5)
    d = sint(0.4, seed=3).assign(rv=lambda x: x["E0"] * np.exp(0.4 * x["s"] + rng.normal(0, 0.8, len(x))))
    L = PN.sloj_nk(*args(d))
    beta, u = oracle_beta(d)
    D, dj, _ = PL.kalendar(d["date"], d["tp"])
    np.testing.assert_allclose(L["u"], u, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(L["beta"], beta)
    np.testing.assert_allclose(L["m"], np.exp(beta[dj] * u), rtol=1e-14)
    np.testing.assert_allclose(L["E"], d["E0"] * L["m"], rtol=1e-14)
    assert (L["beta"] > 0).any()


def test_nk_stroki_ne_po_bumage_i_date_otkaz_i_nul_dlya_pustogo_sloya():
    d = sint()
    with pytest.raises(ValueError):
        PN.sloj_nk(*args(d.iloc[::-1].reset_index(drop=True)))
    a = args(d)
    L = PN.sloj_nk(*a[:6], None)  # нет рядов h1 — слой пуст
    assert (L["m"] == 1.0).all() and (L["E"] == a[4]).all() and (L["beta"] == 0.0).all()


def test_kontrol_sdvig_250_vnutri_bumagi_beta_nastoyashchaya():
    rng = np.random.default_rng(2)
    d = sint(0.5).assign(rv=lambda x: x["E0"] * np.exp(0.5 * x["s"] + rng.normal(0, 0.5, len(x))))
    a = args(d)
    L = PN.sloj_nk(*a)
    K = PN.sloj_nk(*a, sdvig=250, beta=L["beta"])
    s = (d["lnF1"] - np.log(d["E0"])).to_numpy()
    s_sdv = np.concatenate([np.roll(s[d["ticker"] == t], 250) for t in TICKERS])  # строки идут по бумаге
    D, dj, _ = PL.kalendar(d["date"], d["tp"])
    np.testing.assert_allclose(K["u"], s_sdv - PK.nakopitelnoe_srednee(s_sdv, dj, len(D)), atol=1e-12)  # s̄ пересчитан по сдвинутому ряду
    np.testing.assert_array_equal(K["beta"], L["beta"])
    assert np.abs(K["m"] - L["m"]).max() > 0


def podmena_rv(d, dd, beta0=0.5):
    """rv со строк tp > dd заменён на ряд с обратной связью с s."""
    rv = d["rv"].copy()
    m = d["tp"] > dd
    rv[m] = d["E0"][m] * np.exp(-2 * beta0 * d["s"][m])
    return rv


def beta_do_d(d, dd, rv):
    L = PN.sloj_nk(*args(d, rv=rv))
    D = np.sort(d["date"].unique())
    return L["beta"][D <= dd], L["m"][(d["date"] <= dd).to_numpy()]


def test_utechka_beta_ne_zavisit_ot_strok_tp_bolshe_d_i_mutaciya_a_lovitsya(monkeypatch):
    d = sint(0.5, seed=4).assign(rv=lambda x: x["E0"] * np.exp(0.5 * x["s"]))
    dd = pd.Timestamp(np.sort(d["date"].unique())[330])
    b0, m0 = beta_do_d(d, dd, d["rv"])
    b1, m1 = beta_do_d(d, dd, podmena_rv(d, dd))
    assert (b0 == b1).all() and (m0 == m1).all() and (b0 > 0).any()
    with monkeypatch.context() as mp:  # (а) в оценку входят все строки, в том числе tp > d
        mp.setattr(PN, "chislo_izvestnyh", lambda tp, D: np.full(len(D), len(tp)))
        b2, _ = beta_do_d(d, dd, podmena_rv(d, dd))
        b3, _ = beta_do_d(d, dd, d["rv"])
    assert (b2 != b3).any()


def test_utechka_s_ne_zavisit_ot_strok_date_bolshe_d_i_mutaciya_b_lovitsya(monkeypatch):
    d = sint(0.5, seed=6).assign(rv=lambda x: x["E0"] * np.exp(0.5 * x["s"]))
    dd = pd.Timestamp(np.sort(d["date"].unique())[330])
    pert = d["lnF1"].where(d["date"] <= dd, d["lnF1"] + 1.7 * (np.arange(len(d)) % 3))  # ряды пула после d заменены
    ok = (d["date"] <= dd).to_numpy()
    u0, u1 = PN.sloj_nk(*args(d))["u"][ok], PN.sloj_nk(*args(d, lnF1=pert))["u"][ok]
    assert (u0 == u1).all()
    with monkeypatch.context() as mp:  # (б) s̄ — среднее по всей выборке
        mp.setattr(PN, "s_proshloe", lambda x, dj, T: np.full(len(x), float(np.mean(x))))
        v0, v1 = PN.sloj_nk(*args(d))["u"][ok], PN.sloj_nk(*args(d, lnF1=pert))["u"][ok]
    assert np.abs(v0 - v1).max() > 0.1


def test_s_proshloe_rastushchee_srednee_vklyuchaya_d():
    dj = np.array([0, 0, 1, 2, 2, 2])
    x = np.array([1.0, 3.0, 5.0, 2.0, 4.0, 6.0])
    exp = [2.0, 2.0, 3.0, 21 / 6, 21 / 6, 21 / 6]  # среднее всех строк с номером даты ≤ даты строки (равный вес строки)
    np.testing.assert_allclose(PN.s_proshloe(x, dj, 3), exp, rtol=1e-14)
