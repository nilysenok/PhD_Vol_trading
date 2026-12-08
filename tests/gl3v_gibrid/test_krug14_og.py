"""Круг 14 (Z24, К17): хвостовой порог (`hvost`) и слой Ог. Известные ответы: квантиль 95 % по строкам строго прошлых дат, 252 известные даты, Ог «в лоб» (b, x, τ, подтяжка только выше порога, Э⁰ и g², контроль со сдвигом 250 строк по бумаге);
«прогноз на d не меняется при подмене rv со строк tp > d и данных со строк date > d»; мутации (а) квантиль по всей выборке или с датой d, (б) в Ог нет порога, (е) Ог применён к слагаемому g²; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import hvost as HV, pravila_og as OG

TICKERS = ("A", "B", "C")
ND, AKT = 300, 252


def sint(seed=0):
    """Лента (по бумаге и дате): будни подряд, tp — следующий будень, Э⁰ случайное, ln S = ln Э⁰ + шум со сдвигом, гэп каждая 11-я строка бумаги (g² = 3e-5)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=ND + 1)
    rows = []
    for t in TICKERS:
        for j in range(ND):
            e0 = float(np.exp(rng.normal(np.log(1e-4), 0.3)))
            gap = float(j % 11 == 5)
            vspl = 1.5 * float(gap and j >= 260)  # на строках гэпа после 260-й даты S сильно выше F: слой гарантированно действует и на строках с g²
            rows.append(dict(ticker=t, date=cal[j], tp=cal[j + 1], j=j, E0=e0, g2=3e-5 * gap, gap=gap, lnS=float(np.log(e0) + rng.standard_t(3) * 0.3 + 0.1 + vspl), rv=e0 * float(np.exp(rng.normal(0.0, 0.5)))))
    d = pd.DataFrame(rows)
    d["E"] = d["E0"] + d["g2"]
    return d


def args(d, lnS=None):
    return d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), pd.Categorical(d["ticker"]).codes, d["E"].to_numpy(float), d["E0"].to_numpy(float), (d["lnS"].to_numpy(float) if lnS is None else lnS)


def oracle(d, sdvig=0):
    """Ог «в лоб»: b — среднее r по строкам с датой ≤ даты строки; τ — np.quantile(x строк с датой < d, 0,95); действует при j ≥ 252 (nk = j: tp каждой даты — следующая); dln = max(0, x − τ)."""
    s = d["lnS"].to_numpy(float).copy()
    if sdvig:
        for t in TICKERS:
            m = (d["ticker"] == t).to_numpy()
            s[m] = np.roll(s[m], sdvig)
    r = s - np.log(d["E0"].to_numpy(float))
    j = d["j"].to_numpy()
    b = np.array([r[j <= k].mean() for k in j])
    x = r - b
    dln = np.zeros(len(d))
    for i, k in enumerate(j):
        if k >= AKT and (j < k).any():
            dln[i] = max(0.0, x[i] - np.quantile(x[j < k], 0.95))
    return x, dln


# ---- хвостовой порог ---------------------------------------------------------------------------------------------------------------------------
def test_porog_kvantil_95_po_strokam_strogo_proshlyh_dat():
    dj, x = np.array([0, 0, 1, 1, 2, 3]), np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    tau = HV.porog(dj, x, 5)
    assert HV.Q == 0.95 and np.isnan(tau[0]) and np.isfinite(tau[1:]).all()
    for j, k in ((1, 2), (2, 4), (3, 5), (4, 6)):
        assert tau[j] == np.quantile(x[:k], 0.95)  # дата j: строки дат < j; дата 4 — все шесть строк
    assert tau[1] == pytest.approx(1.95, abs=1e-12) and tau[2] == pytest.approx(3.85, abs=1e-12)  # ручной ответ: 1 + 0,95·(2 − 1); 3 + 0,85·(4 − 3)


def test_porog_propuskaet_nechislovye_znacheniya_i_ne_zavisit_ot_poryadka_strok():
    dj, x = np.array([1, 0, 0, 2, 1]), np.array([4.0, np.nan, 2.0, 7.0, 3.0])
    tau = HV.porog(dj, x, 3)
    assert np.isnan(tau[0]) and tau[1] == 2.0 and tau[2] == np.quantile([2.0, 4.0, 3.0], 0.95)


def test_porog_plohie_vhody_otkaz():
    with pytest.raises(ValueError):
        HV.porog([0, 1], [1.0], 2)
    with pytest.raises(ValueError):
        HV.porog([0, 1], [1.0, 2.0], 2, q=1.0)


def test_dejstvuet_s_252_izvestnyh_dat_i_prevyshenie_tolko_vyshe_poroga():
    np.testing.assert_array_equal(HV.dejstvuet([0, 251, 252, 253]), [False, False, True, True])
    np.testing.assert_allclose(HV.prevyshenie([1.0, 2.0, 3.0, np.nan, 5.0], [2.0, 2.0, 2.0, 1.0, np.nan]), [0.0, 0.0, 1.0, 0.0, 0.0])


# ---- Ог: известные ответы ----------------------------------------------------------------------------------------------------------------------
def test_og_v_lob_b_x_tau_i_podtyazhka_tolko_vyshe_poroga():
    d = sint()
    r = OG.sloj_og(*args(d))
    x, dln = oracle(d)
    np.testing.assert_allclose(r["x"], x, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(r["dln"], dln, rtol=1e-9, atol=1e-12)
    assert r["srab"].sum() > 0 and (dln[d["j"] < AKT] == 0).all() and (r["dln"][d["j"] < AKT] == 0).all()  # слой действует, до 252 дат — нет
    np.testing.assert_allclose(r["E0"], d["E0"] * np.exp(dln), rtol=1e-14)
    np.testing.assert_allclose(r["E"], d["E"] * np.exp(dln), rtol=1e-14)
    assert (r["E0"] >= d["E0"]).all()  # подтяжка только вверх
    assert (r["E0"][r["dln"] == 0] == d["E0"].to_numpy()[r["dln"] == 0]).all()  # ниже порога прогноз не меняется побитно


def test_og_slagaemoe_g2_ne_trogaetsya_i_na_h1_sloj_pust():
    d = sint()
    r = OG.sloj_og(*args(d))
    gap = (d["gap"] == 1).to_numpy() & r["srab"]
    assert gap.any()
    np.testing.assert_allclose(r["E0"][gap], d["E0"].to_numpy()[gap] * np.exp(r["dln"][gap]), rtol=1e-14)  # Э⁰* — из Э⁰, а не из Э = Э⁰ + g²
    p = OG.sloj_og(*args(d)[:6], None)  # на h1 столбцов S нет — слой пуст
    assert (p["E"] == d["E"]).all() and (p["E0"] == d["E0"]).all() and not p["srab"].any()


def test_og_kontrol_sdvig_250_strok_vnutri_bumagi():
    d = sint()
    r = OG.sloj_og(*args(d), sdvig=OG.SDVIG_KONTROL)
    x, dln = oracle(d, 250)
    assert OG.SDVIG_KONTROL == 250
    np.testing.assert_allclose(r["x"], x, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(r["dln"], dln, rtol=1e-9, atol=1e-12)
    assert np.abs(r["dln"] - OG.sloj_og(*args(d))["dln"]).max() > 1e-3  # контроль отличается от настоящего слоя


def test_og_plohie_vhody_otkaz():
    d = sint()
    a = list(args(d))
    a[2] = a[2].copy()
    a[2][3] = 0.0
    with pytest.raises(ValueError):
        OG.sloj_og(*a)
    with pytest.raises(ValueError, match="пуст"):
        OG.sloj_og(*(np.array([], dtype=x.dtype) for x in args(d)))
    with pytest.raises(ValueError):
        OG.sloj_og(*args(d)[:6], np.asarray(d["lnS"])[::-1][:10])


# ---- утечка и мутации (а), (б), (е) ------------------------------------------------------------------------------------------------------------
def podmena(d, k):
    """rv со строк tp > даты номер k ×3,7; ln S и Э⁰ со строк date > k заменены (ln S + 0,5 · (j % 3); Э⁰ ×1,7)."""
    x = d.copy()
    x.loc[x["j"] + 1 > k, "rv"] *= 3.7
    m = x["j"] > k
    x.loc[m, "lnS"] = x.loc[m, "lnS"] + 0.5 * (x.loc[m, "j"] % 3)
    x.loc[m, "E0"] *= 1.7
    x["E"] = x["E0"] + x["g2"]
    return x


def dmax(a, b):
    """Макс. |Δ|; пара NaN — равны, NaN против числа — бесконечность."""
    return float(np.max(np.where(np.isnan(a) & np.isnan(b), 0.0, np.nan_to_num(np.abs(a - b), nan=np.inf))))


def utechka(d, k=275):
    a = OG.sloj_og(*args(d))
    b = OG.sloj_og(*args(podmena(d, k)))
    ok = (d["j"] <= k).to_numpy()
    return max(dmax(a[s][ok], b[s][ok]) for s in ("E", "E0", "dln", "tau", "x")), a


def test_utechka_sintetika_prognoz_na_d_ne_menyaetsya():
    d = sint()
    u, a = utechka(d)
    assert u == 0.0 and a["srab"][(d["j"] <= 275).to_numpy()].any()  # слой действует на проверяемых строках: подмена не вхолостую
    b = OG.sloj_og(*args(podmena(d, 275)))
    assert np.abs(a["dln"][(d["j"] > 275).to_numpy()] - b["dln"][(d["j"] > 275).to_numpy()]).max() > 1e-3  # а после d подмена результат меняет


@pytest.mark.parametrize("side", ["right", "vsya"])
def test_mutaciya_a_kvantil_po_vsej_vyborke_ili_s_datoj_d_lovitsya(monkeypatch, side):
    d = sint()
    with monkeypatch.context() as mp:
        mp.setattr(HV, "konec_proshlogo", (lambda ds, T: np.searchsorted(ds, np.arange(T), side="right")) if side == "right" else (lambda ds, T: np.full(T, len(ds))))
        u, _ = utechka(d)
        x, dln = oracle(d)
        r = OG.sloj_og(*args(d))
    assert np.abs(r["dln"] - dln).max() > 1e-4  # известный ответ нарушен
    assert side == "right" or u > 0  # по всей выборке — утечка из будущего


def test_mutaciya_b_v_og_net_poroga_podtyazhka_pri_lyubom_x_bolshe_0(monkeypatch):
    d = sint()
    x, dln = oracle(d)
    with monkeypatch.context() as mp:
        mp.setattr(OG, "poroga_og", lambda dj, x_, T: np.zeros(T))
        r = OG.sloj_og(*args(d))
    act = (d["j"] >= AKT).to_numpy()
    np.testing.assert_allclose(r["dln"][act], np.maximum(0.0, r["x"][act]), atol=1e-12)
    assert (r["srab"].sum() > 3 * (dln > 0).sum()) and np.abs(r["dln"] - dln).max() > 1e-3


def test_mutaciya_e_og_na_slagaemom_g2_lovitsya(monkeypatch):
    d = sint()
    x, dln = oracle(d)
    with monkeypatch.context() as mp:
        mp.setattr(OG, "vhod_og", lambda E, E0: E)
        r = OG.sloj_og(*args(d))
    gap = (d["gap"] == 1).to_numpy()
    assert np.abs(r["E0"][gap] - (d["E0"] * np.exp(dln)).to_numpy()[gap]).max() > 1e-6  # Э⁰* несёт g²
    assert np.abs(r["dln"] - dln).max() > 1e-4
