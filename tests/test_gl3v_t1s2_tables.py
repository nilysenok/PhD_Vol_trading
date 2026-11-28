"""T1S2: правило (42) на реальных закрытых рядах воспроизводит закрытое решение T1S (S1 h1), устойчивость, снимок эталонов, время. Реестр не трогается."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1s import s_spec as S1
from models_v2.gl3v.t1s2 import s2_calc as C, s2_spec as S, s2_tables as TB


@pytest.fixture(scope="module")
def s1_dev():
    sel = pd.read_parquet(S.OUT / "T1s.S1.KL1.dev.h1.parquet")
    sel["date"] = pd.to_datetime(sel["date"])
    return sel


def test_step_row_reproduces_closed_decision_of_t1s_for_s1(s1_dev):
    """Тот же ряд, то же правило (42), тот же B и seed — те же потеря и граница, что в закрытом `T1/S/decision.json`."""
    old = next(s for s in json.loads((S1.DOCS / "decision.json").read_text(encoding="utf-8"))["h1"]["steps"] if s.get("cand") == "S1")
    r = TB.step_row("chk", ("C1",), 1, S.base_spec(1), "KL1", s1_dev, 0.0)
    assert np.isclose(r["loss_pct"], old["loss_pct"], rtol=0, atol=1e-9) and np.isclose(r["upper90_pct"], old["upper90_pct"], rtol=0, atol=1e-9)
    assert r["passed"] is True and r["B"] == 2000 and r["seed"] == 2811 and r["params"] == 5
    assert r["n_years"] == 5 and r["n_tickers"] == 17 and 0 <= r["years_ok"] <= 5 and 0 <= r["tickers_ok"] <= 17
    assert np.isclose(r["loss_vs_current_pct"], 0.0, atol=1e-12)  # текущая простейшая h1 — сама T1S.S1


def test_stability_counts_years_and_tickers_not_worse_than_exact(s1_dev):
    worse = s1_dev.assign(f=s1_dev["f"] * 3.0)
    good, bad = TB.stability(s1_dev, 1, "dev"), TB.stability(worse, 1, "dev")
    assert bad["years_ok"] == 0 and bad["tickers_ok"] == 0 and good["years_ok"] > bad["years_ok"] and good["tickers_ok"] > bad["tickers_ok"]


def test_refs_snapshot_has_exact_and_current_for_both_horizons():
    r = TB.refs()
    assert set(r) == {"h1.exact", "h1.current", "h5.exact", "h5.current"} and r["h1.current"]["series_id"] == "T1S.S1" and r["h5.current"]["series_id"] == "T1-U5-K6x0"
    assert all(0.2 < v["m17_dev"] < 0.5 and 0.3 < v["m17_full"] < 0.8 for v in r.values())


def test_time_version_positive_and_panel_costs_more_than_one_ticker():
    p = C.panel("dev")
    t = TB.time_spec(p, S.base_spec(5), 5)
    assert all(v > 0 for v in t.values()) and t["fit_ms_panel"] > t["fit_ms_one"]
    assert set(t) == {"fit_ms_one", "pred_ms_one", "fit_ms_panel", "pred_ms_panel"} and TB.THREADS == 1
