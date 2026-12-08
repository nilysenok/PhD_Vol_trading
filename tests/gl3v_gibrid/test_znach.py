"""Значимость У-08: лаг Ньюи — Уэста, p, HLN, Холм, d_t против HAR-J; мутация (в) лаг = 0 (Z03)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from models_v2.gl3v.gibrid import metr, znach
from models_v2.gl3v.stat import core


def ar1(T=500, phi=0.6, mu=0.05, seed=1):
    rng = np.random.default_rng(seed)
    e, x = rng.normal(size=T), np.zeros(T)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + e[t]
    return mu + x


def ref_dm(d, h):
    """Независимый пересчёт по формулам карточки: Бартлетт, γ_k/T, L = max(h − 1, ⌊4(T/100)^{2/9}⌋)."""
    d = np.asarray(d, float)
    T = len(d)
    L = max(h - 1, int(math.floor(4 * (T / 100) ** (2 / 9))))
    xc = d - d.mean()
    g = [float(xc[k:] @ xc[: T - k]) / T for k in range(L + 1)]
    lrv = g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))
    z = d.mean() / math.sqrt(lrv / T)
    zh = z * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return dict(lag=L, lrv=lrv, dm=z, p2=math.erfc(abs(z) / math.sqrt(2)), p1=0.5 * math.erfc(z / math.sqrt(2)),
                dm_hln=zh, p2_hln=float(2 * sps.t.sf(abs(zh), T - 1)), p1_hln=float(sps.t.sf(zh, T - 1)))


def proverit_dm_protiv_etalona():
    for h in (1, 5, 22):
        d = ar1()
        got, ref = znach.dm(d, h), ref_dm(d, h)
        for k, v in ref.items():
            assert math.isclose(got[k], v, rel_tol=1e-9, abs_tol=1e-12), (h, k, got[k], v)


def test_lag_karto4ki_izvestnye_znacheniya():
    assert znach.lag_nw(2325, 1) == 8  # ⌊4·23.25^(2/9)⌋ = 8
    assert znach.lag_nw(2325, 5) == 8
    assert znach.lag_nw(2325, 22) == 21  # h − 1 больше
    assert znach.lag_nw(252, 1) == 4
    assert znach.lag_nw(252, 22) == 21


def test_dm_protiv_nezavisimogo_etalona():
    proverit_dm_protiv_etalona()


def test_dm_lag_menyaet_otvet_pri_avtokorrelyacii():
    d = ar1()
    p_lag = znach.dm(d, 1)["p2"]
    assert p_lag > 2 * 0.001  # на AR(1) с φ = 0.6 дисперсия с лагом заметно больше γ0
    assert znach.dm(d, 1)["lrv"] > core.nw_lrv(d, 0) * 1.5


def test_mutaciya_v_lag_nulevoj_lomaet_sverku(monkeypatch):
    monkeypatch.setattr(znach, "lag_nw", lambda T, h: 0)
    with pytest.raises(AssertionError):
        proverit_dm_protiv_etalona()


def test_sverka_s_gotovym_core_pri_odinakovom_lage(monkeypatch):
    """При одном и том же лаге DM, HLN и односторонний p (t, T − 1) совпадают с `core.dm_from_d`."""
    d = ar1(T=300, seed=4)
    monkeypatch.setattr(core, "lag_of", lambda T, h: znach.lag_nw(T, h))
    for h in (1, 5):
        c, m = core.dm_from_d(d, h), znach.dm(d, h)
        assert math.isclose(c["dm"], m["dm"], rel_tol=1e-12)
        assert math.isclose(c["dm_hln"], m["dm_hln"], rel_tol=1e-12)
        assert math.isclose(c["p1"], m["p1_hln"], rel_tol=1e-12)


def test_dm_nulevoj_ryad_i_postoyannyj():
    z = znach.dm(np.zeros(100), 1)
    assert math.isnan(z["dm"]) and z["p2"] == 1.0 and z["p1"] == 1.0
    alt = znach.dm(np.tile([1.0, -1.0], 100), 1)
    assert abs(alt["mean_d"]) < 1e-15 and alt["p2"] > 0.99


def test_znak_p_odnostoronnij_pravilo_luchshe():
    d = ar1(mu=0.4)
    r = znach.dm(d, 1)
    assert r["dm"] > 0 and r["p1"] < 0.5 and math.isclose(r["p2"], 2 * r["p1"], rel_tol=1e-9)
    n = znach.dm(-d, 1)
    assert n["dm"] < 0 and n["p1"] > 0.5 and math.isclose(n["p1"], 1 - r["p1"], rel_tol=1e-9)  # перепутанный знак — другой ответ


def test_holm_izvestnyj_otvet():
    h = znach.holm([0.01, 0.04, 0.03])
    assert np.allclose(h, [0.03, 0.06, 0.06])  # 0.01·3; 0.03·2; max(0.04·1, 0.06) — монотонно
    assert np.allclose(znach.holm([0.5, 0.9]), [1.0, 1.0])  # 0.5·2 = 1; 0.9·1 = 0.9 → монотонно 1
    assert znach.holm([0.4, 0.6, 0.9]).max() <= 1.0


def panel17(f_rule_mult, n=80, seed=0):
    """17 бумаг, n дней 2020 года; HAR-J = rv·1.5 (плохой), правило = rv·f_rule_mult(i)."""
    rng = np.random.default_rng(seed)
    D = pd.bdate_range("2020-01-02", periods=n)
    rows = []
    for i in range(17):
        for d in D:
            rv = float(np.exp(rng.normal(-8, 0.3)))
            rows.append(dict(ticker=f"T{i:02d}", date=d, tp=d + pd.Timedelta(days=1), rv=rv, f_harj=rv * float(np.exp(rng.normal(0, 0.5))),
                             f_rule=rv * float(np.exp(rng.normal(0, 0.3 * f_rule_mult(i))))))
    return pd.DataFrame(rows)


def test_protiv_harj_summa_d_ravna_raznosti_m17_i_znak():
    P = panel17(lambda i: 1.0)
    r = znach.protiv_harj(P, "f_rule", 1, god=(2020, 2020))
    assert math.isclose(r["mean_d"] * r["T"], r["m17_harj"] - r["m17_pravilo"], rel_tol=1e-9)
    assert r["m17_pravilo"] < r["m17_harj"] and r["dm"] > 0
    assert math.isclose(r["m17_pravilo"], metr.m17(P, "f_rule", (2020, 2020)), rel_tol=1e-12)
    # правило хуже базы (прогнозы поменяли местами): знак d_t и DM меняются
    Q = P.rename(columns={"f_harj": "f_rule", "f_rule": "f_harj"})
    assert znach.protiv_harj(Q, "f_rule", 1, god=(2020, 2020))["dm"] < 0


def test_protiv_harj_bez_2022_snimaet_god_prognoza():
    P = panel17(lambda i: 1.0, n=30)
    Q = P.assign(date=P["date"] + pd.DateOffset(years=2))  # 2022
    R = pd.concat([P, Q], ignore_index=True)
    a = znach.protiv_harj(R, "f_rule", 1, god=(2020, 2022), bez_2022=True)
    assert a["T"] == 30 and math.isclose(a["m17_pravilo"], metr.m17(P, "f_rule", (2020, 2020)), rel_tol=1e-12)
    assert znach.protiv_harj(R, "f_rule", 1, god=(2020, 2022))["T"] == 60


def test_s_holm_gruppy_3_i_9_po_pravilu():
    rows = []
    for rule, base in (("X", 0.001), ("Y", 0.02)):
        for per in ("full", "full_bez2022", "T2019"):
            for h in (1, 5, 22):
                rows.append(dict(pravilo=rule, period=per, h=h, p2=base * h, p1=base * h / 2, p2_hln=base, p1_hln=base))
    out = pd.DataFrame(znach.s_holm(rows))
    x = out[(out["pravilo"] == "X") & (out["period"] == "full")].sort_values("h")
    assert np.allclose(x["p2_holm3"], znach.holm(x["p2"]))
    assert out[out["period"] != "full"]["p2_holm3"].isna().all()
    assert np.allclose(out[out["pravilo"] == "X"]["p2_holm9"].to_numpy(), znach.holm(out[out["pravilo"] == "X"]["p2"]))
    assert (out["p2_holm9"] >= out["p2"] - 1e-15).all()
