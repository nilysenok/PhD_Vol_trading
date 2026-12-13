"""T2S6: калибровка с рамкой КЛ3r — зажим множителя, PIT (закрытые пары t⁺ ≤ d), принятие только по (24)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t2s4 import sel
from models_v2.gl3v.t2s6 import cal


def frame(ratio: float, n_days: int = 400, tickers=("A", "B"), seed: int = 0) -> pd.DataFrame:
    """Синтетика: факт rv = ratio·f·(шум), t⁺ = дата + 22 суток; множитель КЛ3 ≈ ratio."""
    rng = np.random.default_rng(seed)
    d = pd.date_range("2016-01-04", periods=n_days, freq="B")
    rows = [{"date": x, "ticker": t, "f": 1.0 + 0.1 * rng.random(), "tp": x + pd.Timedelta(days=22)} for t in tickers for x in d]
    df = pd.DataFrame(rows)
    df["rv"] = df["f"] * ratio * np.exp(0.05 * rng.normal(size=len(df)))
    return df


def test_rail_clips_multiplier_to_declared_bounds():
    hi, lo, mid = (cal.railed(frame(r)) for r in (3.0, 0.2, 1.0))
    assert hi["c"].max() == cal.RAIL_HI and lo["c"].min() == cal.RAIL_LO and 0.9 < mid["c"].iloc[-1] < 1.1
    assert np.allclose(hi["f"] / frame(3.0)["f"], hi["c"])
    assert hi.attrs["kal"] == cal.VARIANT


def test_rail_mutation_without_clip_is_caught():
    """Мутант «рамка не зажата»: пределы 0 и ∞ дают множитель вне [0,8; 1,25] — свойство зажима нарушается."""
    m = cal.railed(frame(3.0), lo=0.0, hi=np.inf)
    assert m["c"].max() > cal.RAIL_HI


def test_multiplier_is_one_before_enough_closed_pairs():
    r = cal.railed(frame(3.0))
    assert (r["c"].iloc[:40] == 1.0).all()  # первые 40 дат: закрыто меньше MIN_PAIRS = 60 пар (две бумаги, t⁺ = дата + 22 суток) — c = 1
    assert r["c"].iloc[100] == cal.RAIL_HI


def test_pit_future_targets_do_not_change_multiplier_before_their_closing():
    base = frame(1.0)
    cut = pd.Timestamp("2017-06-30")
    c0 = cal.railed(base).sort_values(["ticker", "date"], ignore_index=True)
    bad = base.copy()
    bad.loc[bad["tp"] > cut, "rv"] *= 50.0  # цели, закрытые после cut
    c1 = cal.railed(bad).sort_values(["ticker", "date"], ignore_index=True)
    early = c0["date"] <= cut
    assert np.array_equal(c0.loc[early, "c"].to_numpy(), c1.loc[early, "c"].to_numpy())
    assert not np.array_equal(c0["c"].to_numpy(), c1["c"].to_numpy())  # мощность: после закрытия порча видна


def test_final_frames_kl0_untouched_and_rail_equals_railed_f():
    raw = [frame(2.0)]
    f0 = cal.final_frames(raw, "KL0", "x", 22)[0]
    assert list(f0.columns) == sel.KEYS and np.array_equal(f0["f"].to_numpy(), raw[0]["f"].to_numpy())
    fr = cal.final_frames(raw, cal.VARIANT, "x", 22)[0]
    assert list(fr.columns) == sel.KEYS and np.array_equal(fr["f"].to_numpy(), cal.railed(raw[0])["f"].to_numpy())


def test_rows_dev_rail_accepted_only_by_rule_24(monkeypatch):
    raw = [frame(1.0)]
    monkeypatch.setattr(evalu, "pair_L", lambda r, f: None)
    monkeypatch.setattr(evalu, "check", lambda L, h, w: {"M17": 0.5, "rel_pct": -0.2})
    monkeypatch.setattr(evalu, "accepted", lambda r: False)
    rows, pick = cal.rows_dev(raw, "x", 22, True)
    assert pick == "KL0" and rows[0]["variant"] == cal.VARIANT and rows[0]["accepted"] is False
    monkeypatch.setattr(evalu, "accepted", lambda r: True)
    assert cal.rows_dev(raw, "x", 22, True)[1] == cal.VARIANT


def test_rows_dev_without_rail_delegates_to_the_six_variants(monkeypatch):
    monkeypatch.setattr(sel, "rows_dev", lambda raw, label, h: (["six"], "KL0"))
    assert cal.rows_dev([], "x", 22, False) == (["six"], "KL0")
