"""Лестница LG5: записанные выходы согласованы — флаги В2 выведены из чисел той же строки, выбор = первая прошедшая снизу, реестр до рядов, `res` = М17 dev, ряды `.0` и `.K` из одного обучения."""
from __future__ import annotations

import glob
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_lg5 import decide, spec as LS

T = LS.REZ / "STUPENI.csv"
pytestmark = pytest.mark.skipif(not T.exists(), reason="расчёт ещё не выполнен")
YN = {"да": True, "нет": False}


def _rows() -> pd.DataFrame:
    return pd.read_csv(T)


def test_flags_follow_numbers_of_the_same_row():
    gate = LS.gate()
    for _, r in _rows().iterrows():
        cr = r["кризис 2020-02…04, %"]
        want = decide.b2({"m17_full": r["М17 full"], "m17_dev": r["М17 dev"], "tickers_ok": r["бумаг ≤ порога из 17"], "years_ok": r["лет ≤ порога из 5"],
                          "crisis_pct": None if pd.isna(cr) else cr}, gate)
        got = {"gate": YN[r["В2 ворота full ≤ 0,776"]], "tickers": YN[r["В2 бумаги ≥ 14"]], "years": YN[r["В2 годы ≥ 4"]], "crisis": YN[r["В2 кризис ≤ 1,0 %"]], "pass": YN[r["В2 прошла"]]}
        assert got == want, r["id"]


def test_choice_is_first_passing_bottom_up_and_equals_decision_table():
    t, d = _rows(), pd.read_csv(LS.REZ / "RESHENIE.csv")
    assert [s[2] for s in LS.stages()] == t["id"].tolist()
    first = t[t["В2 прошла"] == "да"].iloc[0]
    b2 = d[d["критерий"] == "B2"].iloc[0]
    assert b2["id"] == first["id"] and np.isclose(b2["М17 full"], first["М17 full"]) and "справочно" not in b2["пометка"]
    assert all("на выбор не влияет" in x for x in d[d["критерий"].isin(["B1", "B3"])]["пометка"])
    assert (t["допущена к выбору"] == "да").all()  # условие HAR-J к бустингам не относится


def test_reserve_is_100_times_one_minus_m17_over_goal():
    t = _rows()
    assert np.allclose(t["запас к цели, %"], 100 * (1 - t["М17 full"] / LS.goal()), atol=1e-9)


def test_registry_rows_before_series_code_sha_and_res_equal_m17_dev():
    t, rows = _rows(), [r for r in reestr.read() if r["id"].startswith("LG5L.")]
    reg, res = {r["id"]: r for r in rows if r["kind"] == "reg"}, {r["id"]: r for r in rows if r["kind"] == "res"}
    assert set(reg) == set(res) == set(LS.NEW_IDS) and len(reg) == 15
    first_series = min(os.path.getmtime(p) for p in glob.glob(str(LS.OUT / "*.parquet")))
    assert max(datetime.fromisoformat(r["time"]).timestamp() for r in reg.values()) <= first_series + 1  # реестр раньше рядов (секунды округления)
    assert {r["code_sha"] for r in reg.values()} == {LS.code_sha()}, "код после регистрации менялся"
    for i, r in res.items():
        assert abs(float(r["qlike_dev"]) - float(t.loc[t["id"] == i, "М17 dev"].iloc[0])) < 1e-12


def test_no_series_after_2025_and_three_seeds_per_structure():
    for s in LS.STRUCTS:
        for seed in LS.SEEDS:
            d = pd.read_parquet(LS.raw_path(s.sid, seed))
            assert d["date"].max() <= pd.Timestamp("2025-12-31") and d["date"].dt.year.min() == 2017 and np.isfinite(d["f"]).all() and (d["f"] > 0).all()
            meta = json.loads(LS.raw_path(s.sid, seed).with_suffix(".json").read_text())
            assert meta["seed"] == seed and {m["n_trees"] for m in meta["models"]} == {s.n} and {m["leaves"] for m in meta["models"]} == {s.n * s.n_leaves}
            assert [m["model_year"] for m in meta["models"] if m["year"] in (2017, 2019, 2021, 2023, 2025)] == [2017, 2019, 2021, 2023, 2025]


def test_controls_recorded_zero_deviation():
    k = json.loads((LS.REZ / "KONTROLI.json").read_text())["controls"]
    assert k["ok"] and not k["bad"] and max(k["series"].values()) <= 1e-9 and len(k["series"]) == 9
