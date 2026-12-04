"""Лист Р: ядро разложения на синтетике с известным ответом; мутанты — копии `razl_core.py` во временном каталоге."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import razl_core as C

SRC = Path(C.__file__)
TICKERS = [f"T{i:02d}" for i in range(17)]


def _dates():
    return pd.bdate_range("2017-01-02", "2025-12-30")[::40]


def frame(f_mult: float, rv_scale: float = 1.0) -> pd.DataFrame:
    rows = [(d, t, rv_scale * (1.0 + 0.1 * (i % 7)), 0.0) for i, d in enumerate(_dates()) for t in TICKERS]
    df = pd.DataFrame(rows, columns=["date", "ticker", "rv", "f"])
    df["f"] = df["rv"] * f_mult
    return df


def q(r: float) -> float:
    return r - math.log(r) - 1.0  # QLIKE при отношении r = rv / f


def mutant(tmp_path: Path, old: str, new: str):
    text = SRC.read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    p = tmp_path / "razl_core_mut.py"
    p.write_text(text.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("razl_core_mut", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_node_loss_mean_of_seed_losses_known_answer():
    a, b = frame(2.0), frame(0.5)  # r = 0.5 и r = 2
    L = C.node_loss([a, b])
    expect = (q(0.5) + q(2.0)) / 2
    assert np.allclose(L["loss"], expect, atol=1e-12)
    assert abs(expect - q(0.8)) > 0.2  # среднее прогнозов (f = 1,25·rv) дало бы q(0,8) — иное число


def test_node_loss_mutants_first_seed_and_mean_forecast_caught(tmp_path):
    a, b = frame(2.0), frame(0.5)
    good = C.node_loss([a, b])["loss"].to_numpy()
    m1 = mutant(tmp_path, "for d in cols], axis=0)", "for d in cols[:1]], axis=0)")  # № 221 а: первое зерно
    assert not np.allclose(m1.node_loss([a, b])["loss"].to_numpy(), good)
    m2 = mutant(tmp_path, "np.mean([evalq.qlike(d.loc[idx, \"rv\"].to_numpy(), d.loc[idx, \"f\"].to_numpy()) for d in cols], axis=0)",
                "evalq.qlike(cols[0].loc[idx, \"rv\"].to_numpy(), np.mean([d.loc[idx, \"f\"].to_numpy() for d in cols], axis=0))")  # среднее прогнозов
    assert not np.allclose(m2.node_loss([a, b])["loss"].to_numpy(), good)


def test_node_loss_filters_and_refusals():
    a = frame(1.0)
    a.loc[a.index[:5], "rv"] = 0.0  # rv ≤ 0 отброшены
    a.loc[a.index[:5], "f"] = 1.0
    assert len(C.node_loss([a])) == len(a) - 5
    bad = frame(1.0)
    bad.loc[bad.index[3], "f"] = -1.0
    with pytest.raises(C.TargetMismatch):
        C.node_loss([bad])
    with pytest.raises(C.TargetMismatch):
        C.node_loss([frame(1.0), frame(1.0, rv_scale=1.5)])  # цель зёрен разная


def test_wide_common_rows_and_target_mismatch():
    a, b = C.node_loss([frame(2.0)]), C.node_loss([frame(0.5)]).iloc[10:]
    W = C.wide({"a": a, "b": b})
    assert len(W) == len(b) and list(W.columns) == ["rv", "year", "a", "b"]
    with pytest.raises(C.TargetMismatch):
        C.wide({"a": a, "c": C.node_loss([frame(1.0, rv_scale=2.0)])})


def test_m17_and_d1_known_answer_constant_ratio():
    W = C.wide({"x": C.node_loss([frame(2.0)])})
    for w in ("full", "dev"):
        v, n = C.m17_in(W, "x", w, {})
        assert abs(v - q(0.5)) < 1e-12 and n > 0
        assert abs(C.d1_in(W, "x", w, {}) - q(0.5)) < 1e-12
    n_dev = C.m17_in(W, "x", "dev", {})[1]
    n_y = C.m17_in(W, "x", "y2225", {})[1]
    assert 0 < n_dev < C.m17_in(W, "x", "full", {})[1] and 0 < n_y


def test_m17_refuses_other_than_17_tickers():
    d = frame(2.0)
    d = d[d["ticker"] != "T00"]
    W = C.wide({"x": C.node_loss([d])})
    with pytest.raises(Exception):
        C.m17_in(W, "x", "full", {})


VALS = {"a": 1.0, "b": 0.8, "c": 0.5}
SEQ = [(0, "a"), (1, "b"), (2, "c")]


def test_ladder_known_answer_and_identity():
    r = C.ladder(VALS, SEQ, all_ids=range(3))
    assert [round(s["delta"], 12) for s in r["steps"]] == [-0.2, -0.3]
    assert [round(s["dolya"], 9) for s in r["steps"]] == [40.0, 60.0] and abs(r["total"] + 0.5) < 1e-12
    assert abs(r["residual"]) < 1e-12 and all(s["delta"] < 0 for s in r["steps"])  # знак: улучшение < 0
    skipped = C.ladder(VALS, [(0, "a"), (2, "c")], all_ids=range(3))["steps"][0]["skipped"]
    assert skipped == [1]  # объединённый узел назван


def test_ladder_mutants_caught(tmp_path):
    drop = mutant(tmp_path, "for i in range(1, len(seq)):", "for i in range(2, len(seq)):")  # выброшенный шаг
    with pytest.raises(drop.IdentityError):
        drop.ladder(VALS, SEQ)
    sign = mutant(tmp_path, "delta = vals[cc] - vals[pc]", "delta = vals[pc] - vals[cc]")  # знак Δ
    with pytest.raises(sign.IdentityError):
        sign.ladder(VALS, SEQ)
    base = mutant(tmp_path, "delta = vals[cc] - vals[pc]", "delta = vals[cc] - vals[seq[0][1]]")  # вклад от неверной базы
    with pytest.raises(base.IdentityError):
        base.ladder(VALS, SEQ)
    assert C.TOL_ID == 1e-9  # допуск тождества — объявленный


def test_sequences_a_and_b_and_refusal():
    ca = {i: f"a{i}" for i in range(8)}
    cb = {i: f"b{i}" for i in range(8)}
    s = C.sequences(ca, cb, [0, 4, 7])
    assert s["A"] == [(0, "a0"), (4, "a4"), (7, "a7")]
    assert s["B"] == [(0, "a0"), (0, "b0"), (4, "b4"), (7, "b7")]  # калибровка первой: узел 0 без КЛ, затем с КЛ1
    with pytest.raises(ValueError):
        C.sequences(ca, cb, [0, 4])
