"""Р5-TAB2, таблица 2.6: формулы 23 собственных признаков; сверка с features_all на синтетике (известный ответ, мутант) и на реальных данных."""
from __future__ import annotations

import csv
import datetime as dt

import numpy as np
import pandas as pd

from models_v2.gl3v.t2tab import src, t_own

CHECKED = ("rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "jump", "rv_annualized", "bv_annualized", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22")


def _frame(n: int = 80, seed: int = 3) -> pd.DataFrame:
    """Два тикера; признаки считаются циклами «вручную», независимо от кода генератора."""
    rng = np.random.default_rng(seed)
    parts = []
    for tk in ("A", "B"):
        rv = rng.uniform(1.0, 3.0, n) * 1e-4
        bv = rv * rng.uniform(0.5, 1.2, n)
        jump = np.maximum(rv - bv, 0)
        d = {"date": [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(n)], "ticker": tk, "rv": rv, "bv": bv, "jump": jump,
             "rsv_pos": rv * 0.4, "rsv_neg": rv * 0.6}
        d["rv_d"] = [np.nan] + list(rv[:-1])
        for name, w in t_own.LAGS.items():
            d[name] = [np.nan] + [float(np.mean(rv[max(0, i - w + 1): i + 1])) for i in range(n - 1)]
        for name, c in t_own.ANN.items():
            d[name] = np.sqrt(d[c]) * np.sqrt(252)
        for name, k in t_own.SH.items():
            d[name] = [np.nan] * k + list(jump[:-k])
        parts.append(pd.DataFrame(d))
    return pd.concat(parts, ignore_index=True)


def test_known_answer_synthetic_all_match():
    out = t_own.verify(_frame())
    assert all(out[n].startswith("совпало с features_all") for n in CHECKED), {n: out[n] for n in CHECKED}
    # ячейка вручную: rv_w в строке 6 тикера A = среднее rv[1..5]
    d = _frame()
    a = d[d.ticker == "A"].reset_index(drop=True)
    assert abs(a.loc[6, "rv_w"] - a.loc[1:5, "rv"].mean()) < 1e-18


def test_mutation_shift_by_two_and_window_off_by_one_are_caught():
    d = _frame()
    d["rv_d"] = d.groupby("ticker")["rv"].shift(2)
    assert t_own.verify(d)["rv_d"].startswith("РАСХОЖДЕНИЕ")
    d = _frame()
    d["rv_w"] = d.groupby("ticker")["rv"].transform(lambda x: x.rolling(6, min_periods=1).mean().shift(1))
    assert t_own.verify(d)["rv_w"].startswith("РАСХОЖДЕНИЕ")
    d = _frame()
    d["jump"] = d["rv"] - d["bv"]  # без max(·, 0)
    assert t_own.verify(d)["jump"].startswith("РАСХОЖДЕНИЕ")


def test_mutation_finiteness_mismatch_is_caught():
    d = _frame()
    d.loc[10, "rv_m"] = np.nan  # значение там, где формула его даёт
    assert t_own.verify(d)["rv_m"].startswith("РАСХОЖДЕНИЕ")


def test_load_own_cuts_2026_at_read(tmp_path):
    cols = ["date", "ticker", "rv", "bv", "jump", "rv_d", *t_own.LAGS, *t_own.ANN, *t_own.SH, "rsv_pos", "rsv_neg"]
    row = {c: 1.0 for c in cols}
    df = pd.DataFrame([{**row, "date": dt.date(2025, 12, 30), "ticker": "A"}, {**row, "date": dt.date(2026, 1, 12), "ticker": "A"}])
    p = tmp_path / "f.parquet"
    df.to_parquet(p)
    got = t_own.load_own(p)
    assert list(got["date"]) == [dt.date(2025, 12, 30)]


def test_real_table_all_23_formulas_and_no_mismatch():
    with open(src.OUT / "2_6_priznaki.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["block"] == "Собственные признаки акции"]
    assert len(rows) == 23 and all(r["formula"] and r["formula"] != "не воспроизведено листом" for r in rows)
    assert not [r["feature"] for r in rows if "РАСХОЖДЕНИЕ" in r["check_on_data"]]
    assert sorted(r["feature"] for r in rows if r["check_on_data"].startswith("совпало")) == sorted(CHECKED)
    assert {r["feature"] for r in rows if r["check_on_data"].startswith("нет источника")} == {
        "rv", "bv", "rv_morning", "rv_midday", "rv_evening", "volume", "close", "rskew", "rkurt"}
    assert set(t_own.OWN) == set(src.literal(src.GL / "common/data.py", "OWN_FEATURES"))
