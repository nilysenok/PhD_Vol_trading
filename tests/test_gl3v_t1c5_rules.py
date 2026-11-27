"""T1 цикл 5 и U6: правило (10), выбор принятой гипотезы, сверка рядов с движком, отказ full без принятой, порядок реестра."""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.t1c5 import c5_engine, c5_run, c5_tables as T, u6_tables as U


def tab(m_simple: float, p_dev: float, m_precise: float = 0.40, goal_ok: bool = True) -> pd.DataFrame:
    return pd.DataFrame([{"key": "FINAL", "params": 25, "inputs": 2, "M17_full_KL": m_precise, "p1_dev_precise_better": None},
                         {"key": "K6x0", "params": 20, "inputs": 1, "M17_full_KL": m_simple, "p1_dev_precise_better": p_dev}])


def test_rule10_simple_passes_all_conditions():
    d = U.decide(tab(0.401, 0.30))
    assert d["simple"] == "K6x0" and d["recommended"] == "K6x0"


def test_rule10_fails_goal_or_dev_gives_precise():
    assert U.decide(tab(U.GOAL + 0.01, 0.30))["simple"] == "FINAL"  # цель не достигнута
    assert U.decide(tab(0.401, 0.049))["simple"] == "FINAL"  # на dev простая хуже точной (p < 0,05)


def test_rule10_recommended_precise_if_simple_worse_than_2_percent():
    d = U.decide(tab(0.41, 0.30))  # 0,41 / 0,40 = 1,025 > 1,02
    assert d["simple"] == "K6x0" and d["recommended"] == "FINAL"


def test_rule10_candidate_not_simpler_is_not_considered():
    t = tab(0.30, 0.9)
    t.loc[t["key"] == "K6x0", ["params", "inputs"]] = [25, 2]  # не проще по (параметры, входы)
    assert U.decide(t)["simple"] == "FINAL"


def test_pick_simplest_within_half_point_and_none():
    r = pd.DataFrame({"hyp": ["H1", "H2"], "delta": [1.0, 1.4], "accepted": [True, True]})
    assert T.pick(r) == "H1"  # H2 лучше на 0,4 п.п. < 0,5 — берётся более простая
    r["delta"] = [1.0, 2.0]
    assert T.pick(r) == "H2"
    assert T.pick(r.assign(accepted=False)) is None


def test_engine_forecast_equals_stored_series_h1_h2_L1():
    for sfx in ("H1", "L2"):
        got = c5_engine.forecast(sfx)
        old = pd.read_parquet(c5_engine.engine.OUT / f"T1-C5-{sfx}_h22.parquet")
        assert got.equals(old)


def test_full_refused_without_accepted(monkeypatch, tmp_path):
    (tmp_path / "decision.json").write_text('{"selected": null}')
    monkeypatch.setattr(c5_run, "DOCS", tmp_path)
    assert c5_run.run_full() == 1


def test_unknown_flag_refuses_without_write():
    assert c5_run.main(["--chek"]) == 2 and c5_run.main(["--dev", "X9"]) == 2


def test_registry_cycle5_registered_before_results():
    from models_v2.gl3v.common import reestr
    rows = [r for r in reestr.read() if r["team"] == "T1" and r["cycle"] == "5"]
    pos = {(r["kind"], r["id"]): i for i, r in enumerate(rows)}
    assert len({i for k, i in pos if k == "reg"}) == 6
    assert all(pos[("reg", i)] < pos[("res", i)] for k, i in pos if k == "res")
