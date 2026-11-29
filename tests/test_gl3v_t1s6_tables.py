"""T1S6: таблицы решения на реальных dev-данных проверяются на УЖЕ известном ряде Cjfe (S4), а не на Cjg: потеря и граница против точной совпадают с `T1/S4/decision.json`; годы, бумаги, вклад MTLR
согласованы с суммой. Так расчётный путь решения проверен до регистрации и просмотра Cjg."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1s4 import s4_spec as S4
from models_v2.gl3v.t1s6 import tables as TB


@pytest.fixture(scope="module")
def cjfe():
    f = S4.series_path("Cjfe", "KL1", "dev", 5)
    if not f.exists() or not (S4.DOCS / "decision.json").exists():
        pytest.skip("нет ряда или решения S4")
    ref = next(s for s in json.loads((S4.DOCS / "decision.json").read_text(encoding="utf-8"))["h5"]["steps"] if s["cand"] == "Cjfe")
    return pd.read_parquet(f), ref


def test_step_row_on_cjfe_reproduces_s4_decision(cjfe):
    sel, ref = cjfe
    r = TB.step_row("KL1", sel)
    for k in ("m17_simple", "m17_exact", "loss_pct", "upper90_pct", "cond_a", "cond_b", "passed", "years_ok", "tickers_ok"):
        assert r[k] == pytest.approx(ref[k], abs=1e-12) if isinstance(ref[k], float) else r[k] == ref[k], k
    assert r["cjfe_loss_pct"] == pytest.approx(0.0, abs=1e-9)  # против самой себя потери нет


def test_inputs_snapshot_carries_rejected_precedents_and_cjfe(cjfe):
    from models_v2.gl3v.t1s6 import run as R
    i = R.inputs()
    assert i["s4_p1"]["loss_pct"] == pytest.approx(1.46, abs=0.005) and i["s4_p1"]["upper90_pct"] == pytest.approx(3.26, abs=0.005)
    assert i["s2_p1"]["loss_pct"] == pytest.approx(1.62, abs=0.005) and i["cjfe"]["params"] == 22 and i["exact_h5"]["goal"] == 0.74
    assert i["cjfe_full"]["m17_full"] == pytest.approx(0.6337, abs=5e-5)


def test_mtlr_share_and_year_ticker_tables_are_consistent(cjfe):
    sel, ref = cjfe
    s = TB.mtlr_share(sel)
    yrs, tks = TB.by_year_ticker(sel)
    d = np.array([t["qlike"] - t["qlike_exact"] for t in tks])
    assert len(yrs) == 5 and len(tks) == 17 and s["sum_diff"] == pytest.approx(d.sum(), abs=1e-12)
    assert s["mtlr_diff"] == pytest.approx(next(t["qlike"] - t["qlike_exact"] for t in tks if t["ticker"] == "MTLR"), abs=1e-12)
    assert TB.m17_dev(sel) == pytest.approx(ref["m17_simple"], abs=1e-12)
