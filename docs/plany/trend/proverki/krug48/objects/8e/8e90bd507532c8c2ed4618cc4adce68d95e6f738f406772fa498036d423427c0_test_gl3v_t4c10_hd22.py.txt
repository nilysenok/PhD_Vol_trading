"""Р7-K10, K10-2: DIR22 и доверие HD22 (`dir22`, `hd22`) — известный ответ, PIT и мутации (параметры `pool_lag`, `pool_lt` и monkeypatch). Синтетика; боевых данных и реестра не касается."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c10 import dir22 as DI, hd22 as HD


def panel(nt=3, seed=4, start="2014-06-02", end="2019-12-31"):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(start, end)
    parts = []
    for t in range(nt):
        lat = np.zeros(len(cal))
        for i in range(1, len(cal)):
            lat[i] = 0.95 * lat[i - 1] + rng.normal(0, 0.15)
        parts.append(pd.DataFrame({"date": cal, "ticker": f"T{t}", "rv": np.exp(-8 + 0.3 * t + lat)}))
    return pd.concat(parts, ignore_index=True)


def test_dir22_future_does_not_change_year():
    p = panel()
    base = DI.forecast(p, [2018, 2019])
    q = p.copy()
    q.loc[q["date"] >= "2019-01-01", "rv"] *= 5.0                        # данные 2019 не должны менять прогноз 2018
    new = DI.forecast(q, [2018, 2019])
    a = base[(base["date"] >= "2018-01-01") & (base["date"] < "2019-01-01")]
    b = new.loc[a.index]
    assert np.array_equal(a["dir"].to_numpy(), b["dir"].to_numpy()) and a["dir"].notna().all()


def test_mutation_pool_lag_caught():
    p = panel()
    q = p.copy()
    q.loc[q["date"] >= "2018-04-01", "rv"] *= 5.0                        # меняем данные с апреля 2018; сравниваем строки января–марта 2018
    k = (p["date"] >= "2018-01-01") & (p["date"] < "2018-04-01")
    lag = DI.forecast(p, [2018], pool_lag=300)["dir"][k]
    lag2 = DI.forecast(q, [2018], pool_lag=300)["dir"][k]
    honest = DI.forecast(p, [2018])["dir"][k]
    honest2 = DI.forecast(q, [2018])["dir"][k]
    d0 = np.nanmax(np.abs(honest.to_numpy() - honest2.to_numpy()))
    d1 = np.nanmax(np.abs(lag.to_numpy() - lag2.to_numpy()))
    assert d0 == 0.0, "честный пул: будущее (после 1.1.Y) не меняет прогноз года"
    assert d1 > 1e-6, "мутант «пул с будущим» обязан реагировать на будущие данные"


def test_dir22_known_answer_log_har_on_exact_ar():
    n, nt = 700, 2
    cal = pd.bdate_range("2014-06-02", periods=n)
    rows = []
    for t in range(nt):
        x = np.log(np.exp(-8 + 0.5 * t) * np.exp(np.cumsum(np.zeros(n))))     # постоянный RV: прогноз обязан совпасть с уровнем
        rows.append(pd.DataFrame({"date": cal, "ticker": f"T{t}", "rv": np.exp(x)}))
    p = pd.concat(rows, ignore_index=True)
    out = DI.forecast(p, [2016])
    k = (out["date"] >= "2016-01-01") & (out["date"] < "2017-01-01")
    assert np.allclose(out.loc[k, "dir"], np.log(p.loc[k.to_numpy(), "rv"]), atol=1e-8)


def test_dir22_rejects_nonpositive_target_pairs():
    p = panel(nt=2)
    p.loc[p.index[500], "rv"] = 0.0                                      # RV ≤ 0: цель — вне пула, регрессор — последнее положительное (Д4), без падения
    out = DI.forecast(p, [2018])
    assert np.isfinite(out["dir"].dropna()).all()
    pp, nbad = DI.panel_rv(p)
    assert nbad == 1 and (pp["rvx"] > 0).all()


# ---- κ ----
def kdata(n=2600, nt=3, seed=7, w_true=1.0):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2014-01-01", periods=n // nt)
    d = np.tile(cal.to_numpy(), nt)
    tk = np.repeat(np.arange(nt), len(cal))
    tp = np.tile(np.r_[cal.to_numpy()[1:], np.datetime64("2030-01-01")], nt)
    lat = -8 + rng.normal(size=len(d))
    y = np.exp(lat)
    la = lat + rng.normal(0, 0.8, len(d))                                # плохой прогноз
    lb = lat * w_true + (1 - w_true) * la + rng.normal(0, 0.01, len(d))   # хороший прогноз (w_true = 1 — точен)
    return d, tp, tk, y, la, lb


def test_kappa_known_answer_follows_the_good_forecast():
    d, tp, tk, y, la, lb = kdata()
    k = HD.kappa(d, tp, tk, y, la, lb)
    late = d >= np.datetime64("2016-06-01")
    assert (k[late] == 1.0).all()
    k2 = HD.kappa(d, tp, tk, y, lb, la)                                  # роли поменялись: лучший — первый ряд, κ = 0
    assert (k2[late] == 0.0).all()


def test_kappa_short_pool_gives_zero_and_tie_gives_smaller():
    d, tp, tk, y, la, lb = kdata()
    k = HD.kappa(d, tp, tk, y, la, lb)
    assert (k[d < np.datetime64("2014-01-01") + np.timedelta64(252, "D")] == 0.0).all()
    kt = HD.kappa(d, tp, tk, y, la, la, grid=(0.0, 0.5, 1.0))            # lb = la: потери точек сетки равны побитно, ничья — меньший κ (0)
    assert (kt == 0.0).all()


def kappa_pit_ok(pool_lt=None):
    d, tp, tk, y, la, lb = kdata(seed=11)
    base = HD.kappa(d, tp, tk, y, la, lb, pool_lt=pool_lt)
    y2 = y.copy()
    cut = np.datetime64("2017-03-01")
    fut = tp >= cut
    y2[fut] = y2[fut] * 10.0                                             # исходы, закрывающиеся с 1.3.2017, не должны менять κ строк до 1.3.2017
    new = HD.kappa(d, tp, tk, y2, la, lb, pool_lt=pool_lt)
    k = d < np.datetime64("2017-03-01")
    return bool(np.array_equal(base[k], new[k]))


def test_kappa_pit():
    assert kappa_pit_ok()


def test_mutation_kappa_future_pool_caught():
    assert kappa_pit_ok()
    assert not kappa_pit_ok(lambda s: s + np.timedelta64(60, "D"))        # «закрыто + 60 дней»


def test_hd22l_mutation_uses_y_caught():
    n = 400
    tk = np.zeros(n, int)
    d = pd.bdate_range("2016-01-04", periods=n).to_numpy()
    fr = dict(b0=np.zeros(n), tk=tk, d=d)
    dirv = np.linspace(0, 1, n)
    out = HD.hd22l(fr, dirv, np.ones(n))
    assert np.all(np.diff(out[100:]) >= -1e-12) and out[-1] < 1.0       # среднее прошлых разностей отстаёт от текущего значения
    assert out[0] == 0.0 or np.isfinite(out[0])
