"""Круг 18, часть Г (Z37, К21): слой Эс (`pravila_es`). Известные ответы: степенное среднее «в лоб» (p = 1 — арифметическое `pravila_ea`, p = −1 — гармоническое, p = 0 — геометрическое побитно `pravila_v.ansambl`), монотонность по p,
при данных, где оптимален p = 1 (rv — арифметическое среднее правил строки), выбирается p = 1 (и так для каждого p сетки), до 252 известных дат p = 0, независимый пересчёт p по месяцам, контроль (p по датам сдвинут на 250), Э⁰ — по рядам без g²;
мутация (д) — p выбран по всей выборке (строки tp > d в оценке) — ловится известным ответом «p на датах ≤ d не меняется при подмене rv с tp > d»."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_ea as EA, pravila_es as PE, pravila_l as PL, pravila_nk as PN, pravila_v as V

TICKERS = tuple("ABCD")
ND = 420


def sint(p0=1.0, seed=1, noise=0.0):
    """Будни подряд, tp — следующий день; десять правил — случайный уровень × lognormal(0; 0,5); rv — степенное среднее p0 правил строки (× шум); F10_0 — те же ряды без g² (здесь равны)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2017-01-02", periods=ND + 1)
    d = pd.DataFrame([dict(ticker=t, date=cal[j], tp=cal[j + 1], j=j) for t in TICKERS for j in range(ND)])
    F = np.exp(rng.normal(np.log(1e-4), 0.3, len(d)))[:, None] * np.exp(rng.normal(0, 0.5, (len(d), 10)))
    d["rv"] = PE.stepennoe(F, p0) * np.exp(rng.normal(0, noise, len(d)) if noise else 0.0)
    return d, F


def args(d, F, rv=None, F0=None):
    return (d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), (d["rv"] if rv is None else rv).to_numpy(float), pd.Categorical(d["ticker"]).codes, F, F if F0 is None else F0)


def test_stepennoe_v_lob():
    F = np.array([[1.0, 2.0, 4.0], [3.0, 3.0, 3.0]])
    np.testing.assert_allclose(PE.stepennoe(F, 1.0), [7 / 3, 3.0], rtol=1e-14)  # арифметическое
    np.testing.assert_allclose(PE.stepennoe(F, -1.0), [3 / (1 + 0.5 + 0.25), 3.0], rtol=1e-14)  # гармоническое
    np.testing.assert_allclose(PE.stepennoe(F, 2.0), [np.sqrt((1 + 4 + 16) / 3), 3.0], rtol=1e-14)
    np.testing.assert_allclose(PE.stepennoe(F, 0.5), [((1 + np.sqrt(2) + 2) / 3) ** 2, 3.0], rtol=1e-14)
    np.testing.assert_allclose(PE.stepennoe(F, 4.0), [((1 + 16 + 256) / 3) ** 0.25, 3.0], rtol=1e-14)
    assert (PE.stepennoe(F, 0.0) == V.ansambl(F)).all()  # геометрическое — побитно общий код
    np.testing.assert_allclose(PE.stepennoe(F, 1.0), EA.srednee_arifm(F), rtol=1e-14)
    M = np.column_stack([PE.stepennoe(F, p) for p in PE.P_SETKA])
    assert (np.diff(M[0]) > 0).all()  # степенное среднее растёт по p
    np.testing.assert_allclose(M[1], 3.0, rtol=1e-14)  # равные правила — любое p даёт то же
    with pytest.raises(ValueError):
        PE.stepennoe(np.array([[1.0, -2.0]]), 1.0)


def test_stepennoe_ustoichivo_k_bolshim_stepenyam_i_ravno_nulyu_otkaz_nechisla():
    F = np.array([[1e5, 2e5, 3e5]])
    np.testing.assert_allclose(PE.stepennoe(F, 4.0), ((1e20 + 16e20 + 81e20) / 3) ** 0.25, rtol=1e-12)
    with pytest.raises(ValueError):
        PE.stepennoe(np.array([[1.0, np.nan]]), 2.0)
    with pytest.raises(ValueError):
        PE.stepennoe(np.array([[1.0, np.inf]]), 0.0)


@pytest.mark.parametrize("p0", [-1.0, 0.5, 1.0, 2.0, 4.0])
def test_p_vosstanavlivaetsya_kogda_optimalen_p0(p0):
    d, F = sint(p0)
    L = PE.sloj_es(*args(d, F))
    t = L["tab"]
    assert (t["nk"] >= 252).any() and (t["nk"] < 252).any()
    np.testing.assert_array_equal(t["param"].to_numpy(), np.where(t["nk"] >= 252, p0, 0.0))  # до 252 известных дат p = 0 (геометрическое)
    pos = d["j"].to_numpy() >= 300
    np.testing.assert_allclose(L["E"][pos], PE.stepennoe(F, p0)[pos], rtol=1e-14)
    assert (L["E"][d["j"].to_numpy() < 200] == V.ansambl(F)[d["j"].to_numpy() < 200]).all()


def test_do_252_dat_poboritovo_raven_geometricheskomu():
    d, F = sint(2.0)
    L = PE.sloj_es(*args(d, F))
    ran = (L["p_row"] == 0.0)
    assert ran.any() and (L["E"][ran] == V.ansambl(F)[ran]).all()


def test_e0_po_ryadam_bez_g2():
    d, F = sint(1.0)
    F0 = F * 0.5
    L = PE.sloj_es(*args(d, F, F0=F0))
    pos = L["p_row"] == 1.0
    assert pos.any()
    np.testing.assert_allclose(L["E0"][pos], PE.stepennoe(F0, 1.0)[pos], rtol=1e-14)
    np.testing.assert_allclose(L["E"][pos], PE.stepennoe(F, 1.0)[pos], rtol=1e-14)


def oracle_p(d, F):
    """Независимый пересчёт: p на первую дату месяца — минимум суммы потерь по строкам tp ≤ d₀ при ≥ 252 известных датах; ничья — ближайшее к 0."""
    D = np.sort(d["date"].unique())
    tmin = np.sort(d.groupby("date")["tp"].min().to_numpy())
    mes = pd.Series(D).dt.to_period("M")
    first = {m: D[np.flatnonzero(mes == m)[0]] for m in mes.unique()}
    M = np.column_stack([PE.stepennoe(F, p) for p in PE.P_SETKA])
    out = {}
    for m, d0 in first.items():
        k = (d["tp"] <= d0).to_numpy()
        if not k.any() or int((tmin <= d0).sum()) < 252:
            out[m] = 0.0
            continue
        loss = (d["rv"].to_numpy()[k][:, None] / M[k] + np.log(M[k])).sum(axis=0)
        out[m] = float(PE.P_SETKA[min(range(7), key=lambda i: (loss[i], abs(PE.P_SETKA[i])))])
    return np.array([out[m] for m in mes])


def test_p_v_lob_na_sluchajnyh_dannyh():
    d, F = sint(1.0, seed=7, noise=0.6)
    L = PE.sloj_es(*args(d, F))
    np.testing.assert_array_equal(L["p"], oracle_p(d, F))
    assert len(set(L["p"])) > 1


def test_kontrol_p_po_datam_sdvinut_na_250():
    d, F = sint(1.0, seed=8, noise=0.6)
    a = args(d, F)
    L = PE.sloj_es(*a)
    Kk = PE.sloj_es(*a, PE.SDVIG_KONTROL, L["p"])
    np.testing.assert_array_equal(Kk["p"], np.roll(L["p"], 250))
    D, dj, _ = PL.kalendar(d["date"], d["tp"])
    np.testing.assert_array_equal(Kk["p_row"], np.roll(L["p"], 250)[dj])
    np.testing.assert_allclose(Kk["E"], PE.vybrat(PE.kandidaty(F), Kk["p_row"]), rtol=0)
    assert np.abs(Kk["E"] - L["E"]).max() > 0


def test_p_vne_setki_otkaz():
    with pytest.raises(ValueError):
        PE.vybrat(PE.kandidaty(np.ones((2, 3))), [0.25, 1.0])


def test_utechka_p_ne_zavisit_ot_strok_tp_bolshe_d_i_mutaciya_d_lovitsya(monkeypatch):
    d, F = sint(1.0, seed=9)
    dd = pd.Timestamp(np.sort(d["date"].unique())[330])
    rv2 = d["rv"].where(d["tp"] <= dd, PE.stepennoe(F, -1.0))  # после d оптимален p = −1
    D = np.sort(d["date"].unique())
    p0, p1 = PE.sloj_es(*args(d, F))["p"][D <= dd], PE.sloj_es(*args(d, F, rv=rv2))["p"][D <= dd]
    assert (p0 == p1).all() and (p0 == 1.0).any()
    with monkeypatch.context() as mp:  # (д) p выбран по всей выборке
        mp.setattr(PN, "chislo_izvestnyh", lambda tp, D_: np.full(len(D_), len(tp)))
        q0, q1 = PE.sloj_es(*args(d, F))["p"][D <= dd], PE.sloj_es(*args(d, F, rv=rv2))["p"][D <= dd]
    assert (q0 != q1).any()
