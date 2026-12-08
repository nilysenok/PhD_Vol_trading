"""Движок весов шагом вперёд: известный ответ, независимый пересчёт, утечка и мутации (а), (б), (г) (Z03). Сети и файлов компонент нет."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import metr, pravila_a as A, smes
from models_v2.gl3v.gibrid.smes import Pravilo, Ryad

P_A3 = Pravilo("A3", "A3", 63, False, False)


def sint(n=320, tickers=("A", "B", "C"), h=3, seed=0, f_of=None) -> pd.DataFrame:
    """Строки (ticker, date, tp, rv, f_*): цель через h торговых дней; f_of(rng, lv, rv) → три прогноза (по умолчанию — шум разной силы вокруг уровня)."""
    rng = np.random.default_rng(seed)
    E = pd.bdate_range("2017-01-02", periods=n + h)
    rows = []
    for t in tickers:
        for i in range(n):
            lv = float(np.exp(rng.normal(-8, 0.3)))
            rv = lv * float(np.exp(rng.normal(0, 0.4)))
            f = f_of(rng, lv, rv) if f_of else [lv * float(np.exp(s * rng.normal())) for s in (0.2, 0.4, 0.6)]
            rows.append(dict(ticker=t, date=E[i], tp=E[i + h], rv=rv, f_harj=f[0], f_lgbm=f[1], f_xgb=f[2]))
    return pd.DataFrame(rows)


def ref_a3(df, d, W, tick=None):
    """Независимый пересчёт весов A3: строки tp ≤ d, последние W строк бумаги, среднее по бумагам (общие) или бумага `tick` (свои)."""
    kn = df[df["tp"] <= d]
    mm = {}
    for t, g in kn.groupby("ticker"):
        g = g.sort_values("date").tail(W)
        mm[t] = np.array([metr.qlike(g[f"f_{c}"], g["rv"]).mean() for c in smes.KOMP])
    m = mm[tick] if tick else np.mean(list(mm.values()), axis=0)
    return (1 / m) / (1 / m).sum()


def proverit_a3_protiv_etalona(df, daty=(150, 200, 260, 310), W=63):
    R = Ryad(df)
    for svoi in (False, True):
        w = R.vesa(Pravilo("A3", "A3", W, svoi, False), list(daty))
        for q, j in enumerate(daty):
            for i, t in enumerate(R.tickers):
                assert np.allclose(w[q, i], ref_a3(df, R.D[j], W, t if svoi else None), atol=1e-12), (svoi, j, t)


def test_izvestno_tp_le_d():
    tp = np.array(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"], dtype="datetime64[ns]")
    assert smes.chislo_izvestnyh(tp, np.datetime64("2020-01-03")) == 3  # tp == d известно
    assert smes.chislo_izvestnyh(tp, np.datetime64("2019-12-31")) == 0
    assert smes.chislo_izvestnyh(tp, np.datetime64("2020-01-05")) == 3


def test_chislo_izvestnyh_v_ryade_po_brute_force():
    df = sint(n=80)
    R = Ryad(df)
    for j in (0, 5, 40, 79):
        for i, t in enumerate(R.tickers):
            assert R.k[j, i] == ((df["ticker"] == t) & (df["tp"] <= R.D[j])).sum()


def test_a3_izvestnyj_otvet_postoyannye_poteri():
    """Потери компонент постоянны: Q = QLIKE(r) для f = 1.25, 2, 4 при rv = 1 → w ∝ 1/Q на любом окне."""
    df = sint(f_of=lambda rng, lv, rv: [1.25 * rv, 2.0 * rv, 4.0 * rv])
    q = np.array([(1 / r) - np.log(1 / r) - 1 for r in (1.25, 2.0, 4.0)])
    R = Ryad(df)
    w = R.vesa(Pravilo("A3", "A3", 126, False, False), [200])[0, 0]
    assert np.allclose(w, (1 / q) / (1 / q).sum(), atol=1e-12)
    assert w[0] > w[1] > w[2]


def test_a3_protiv_nezavisimogo_etalona():
    proverit_a3_protiv_etalona(sint())


def test_a3_okno_bierut_poslednie_W_izvestnyh():
    """Смена режима: первые 200 строк компонента 0 лучше, потом — компонента 1; окно W = 63 видит только новый режим."""
    def f_of(rng, lv, rv):
        return [lv, lv * 3, lv * 6]
    df = sint(n=320, f_of=f_of)
    df.loc[df["date"] >= df["date"].unique()[200], ["f_harj", "f_lgbm"]] = df.loc[df["date"] >= df["date"].unique()[200], ["f_lgbm", "f_harj"]].to_numpy()
    R = Ryad(df)
    w = R.vesa(P_A3, [315])[0, 0]
    assert w[1] > w[0]  # к 315-й дате в окне 63 уже компонента 1 (прежняя 0)
    w_exp = R.vesa(Pravilo("A3", "A3", 504, False, False), [315])[0, 0]
    assert w_exp[1] < w[1]


def test_a4_izvestnyj_otvet_ideal():
    """rv = f_lgbm: потеря компоненты 1 равна 0, минимум — вершина (0,1,0); в уровнях и логарифмах, общие и свои."""
    df = sint(f_of=lambda rng, lv, rv: [rv * 2, rv, rv * 3])
    R = Ryad(df)
    for log in (False, True):
        for svoi in (False, True):
            w = R.vesa(Pravilo("A4", "A4", None, svoi, log), [250])[0, 0]
            assert np.allclose(w, [0, 1, 0], atol=1e-9), (log, svoi, w)


def test_a4_izvestnyj_otvet_vnutrennij_optimum():
    """rv = 1, f = (0.5, 2, 100): в уровнях f = w0·0.5 + w1·2 = rv → w0 = 2/3; в логарифмах (w1 − w0)·ln2 = 0 → w0 = 1/2."""
    df = sint(f_of=lambda rng, lv, rv: [0.5 * rv, 2 * rv, 100 * rv])
    R = Ryad(df)
    wu = R.vesa(Pravilo("A4", "A4", None, False, False), [250])[0, 0]
    wl = R.vesa(Pravilo("A4", "A4", None, False, True), [250])[0, 0]
    assert np.allclose(wu, [2 / 3, 1 / 3, 0], atol=0.005)
    assert np.allclose(wl, [0.5, 0.5, 0], atol=0.005)


def test_minimum_simpleksa_ne_huzhe_perebora():
    rng = np.random.default_rng(3)
    rv = np.exp(rng.normal(0, 0.5, 400))
    F = rv[:, None] * np.exp(rng.normal(0, [0.2, 0.4, 0.6], (400, 3)))
    om = np.full(400, 1 / 400)
    w = smes.minimum_simpleksa(F, rv, om, False)
    f_obj = lambda ww: float((om * metr.qlike(np.einsum("ij,j->i", F, ww), rv)).sum())
    g = smes._setka(0.01)
    assert f_obj(w) <= min(f_obj(x) for x in g) + 1e-7
    assert abs(w.sum() - 1) < 1e-12 and (w >= 0).all()


def test_do_126_dat_vse_pravila_A3_A4_ravny_A2():
    df = sint(n=100)
    it = A.schitat(df)
    geo = np.exp(np.log(df.sort_values(["ticker", "date"])[["f_harj", "f_lgbm", "f_xgb"]].to_numpy()).mean(axis=1))
    for q, p in enumerate(it.pravila):
        if p.tip in ("A3", "A4"):
            assert np.allclose(it.F[:, q], geo), p.imya
    assert np.allclose(it.f_meta, geo)
    assert it.R.nk.max() < smes.MIN_ISTORIYA


def proverit_net_utechki(df, daty=("2017-09-04", "2017-12-15")):
    r = A.proverka_utechki(df, daty)
    assert r == {"vesa": 0.0, "prognoz": 0.0, "meta": 0}, r


def test_vesa_na_datu_d_ne_menyayutsya_pri_podmene_rv_s_tp_bolshe_d():
    """Обязательный тест: подмена всех rv со строк tp > d не меняет веса всех 30 правил, прогнозы и выбор A-меты до d."""
    proverit_net_utechki(sint(n=320))


def test_podmena_rv_menyaet_vesa_posle_d():
    """Контроль самого теста: подмена rv с tp > d меняет веса на позднейших датах (теста не пустой)."""
    df = sint(n=320)
    a = A.schitat(df)
    d2 = df.copy()
    m = d2["tp"] > pd.Timestamp("2017-09-04")
    d2.loc[m, "rv"] = d2.loc[m, "rv"] * 3.7 + 0.01
    b = A.schitat(d2)
    assert np.abs(a.Wt["A4_Wexp_obshch_ur"][-1] - b.Wt["A4_Wexp_obshch_ur"][-1]).max() > 1e-3


def test_mutaciya_a_v_okno_vesov_popala_stroka_tp_bolshe_d(monkeypatch):
    """(а) «известно» с запасом в 10 дней: тест утечки и сверка с эталоном обязаны упасть."""
    df = sint(n=320)
    monkeypatch.setattr(smes, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, d + np.timedelta64(10, "D"), side="right"))
    with pytest.raises(AssertionError):
        proverit_net_utechki(df)
    with pytest.raises(AssertionError):
        proverit_a3_protiv_etalona(df)


def test_mutaciya_b_ves_po_tekushchemu_dnyu(monkeypatch):
    """(б) в среднюю потерю окна входит строка текущей даты (её цель ещё неизвестна): утечка и эталон ловят."""
    df = sint(n=320)
    orig = Ryad.okno_srednie

    def mut(self, cs, js, W):
        k0 = self.k
        self.k = np.minimum(k0 + 1, np.array([b - a for a, b in self.sl]))
        try:
            return orig(self, cs, js, W)
        finally:
            self.k = k0

    monkeypatch.setattr(Ryad, "okno_srednie", mut)
    with pytest.raises(AssertionError):
        proverit_net_utechki(df)
    with pytest.raises(AssertionError):
        proverit_a3_protiv_etalona(df)


def srednee_po_strokam(sredn, chislo):
    """Мутант (г): среднее по строкам вместо среднего по бумагам."""
    n = chislo[..., None].astype(float)
    return np.where(n.sum(axis=-2) > 0, (np.nan_to_num(sredn) * n).sum(axis=-2) / np.maximum(n.sum(axis=-2), 1), np.nan)


def proverit_m17_po_bumagam():
    """Бумага A — 200 строк с потерями (1; 1.5), бумага B — 30 последних строк с потерями (3; 1.5): М17 правила 0 равен (1 + 3)/2, не поколоночному среднему строк."""
    df = sint(n=200, tickers=("A", "B"))
    df = df[(df["ticker"] == "A") | (df["date"] >= df["date"].unique()[170])]
    R = Ryad(df)
    L = np.zeros((len(df), 2))
    isA = (R.df["ticker"] == "A").to_numpy()
    L[:, 0], L[:, 1] = np.where(isA, 1.0, 3.0), 1.5
    cs = R.kumsumma(L)
    j = R.T - 1
    sredn, chislo = R.okno_srednie(cs, [j], None)
    assert chislo[0, 0] > 5 * chislo[0, 1] > 0
    m = smes.po_bumagam(sredn, chislo)[0]
    assert np.allclose(m, [2.0, 1.5])
    sel, _, _ = A.vybor_meta(R, L, ["A2", "X"])
    assert sel[j] == 1  # по бумагам лучше правило 1; по строкам выбрали бы правило 0


def test_m17_po_bumagam_a_ne_po_strokam():
    proverit_m17_po_bumagam()


def test_mutaciya_g_m17_po_strokam_vmesto_po_bumagam(monkeypatch):
    monkeypatch.setattr(smes, "po_bumagam", srednee_po_strokam)
    monkeypatch.setattr(A, "po_bumagam", srednee_po_strokam)
    with pytest.raises(AssertionError):
        proverit_m17_po_bumagam()
