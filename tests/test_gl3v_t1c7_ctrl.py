"""T1 цикл 7: контроли CL и CU (сдвиг только отклонений), лаги, правило принятия на известном ответе."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1c7 import c7_calc as C, c7_spec as S, c7_tables as TB


def test_lags_are_20_distinct_within_margins_and_deterministic():
    a = C.lags(1900)
    assert len(a) == len(set(a.tolist())) == 20 and a.min() >= 252 and a.max() <= 1900 - 252
    assert (a == C.lags(1900)).all() and not (a == C.lags(1900, seed=1)).all()


def test_shift_offsets_moves_only_offset_columns_keeps_multiset_and_anchor_columns():
    rng = np.random.default_rng(0)
    n = 40
    Z = rng.normal(size=(2 * n, 7))
    tk = np.array(["A"] * n + ["B"] * n)
    ok = np.ones(2 * n, bool)
    out = C.shift_offsets(Z, tk, ok, 7)
    assert np.array_equal(out[:, 2:], Z[:, 2:])  # скачки не тронуты
    assert not np.array_equal(out[:, :2], Z[:, :2])
    for t in ("A", "B"):
        m = tk == t
        assert np.array_equal(np.sort(out[m, 0]), np.sort(Z[m, 0]))  # распределение в бумаге сохранено
    assert np.array_equal(out[:n, 0], np.roll(Z[:n, 0], 7))  # циклически внутри бумаги
    assert np.array_equal(C.shift_offsets(Z, tk, ok, 0), Z)  # лаг 0 — исходный ряд


def test_shift_skips_rows_with_incomplete_windows():
    Z = np.arange(30.0).reshape(10, 3)
    ok = np.array([False] * 3 + [True] * 7)
    out = C.shift_offsets(Z, np.array(["A"] * 10), ok, 2)
    assert np.array_equal(out[:3], Z[:3])  # непригодные строки не перемещаются


def test_level_control_is_pit_common_multiplier():
    d = pd.bdate_range("2017-01-02", periods=300)
    rng = np.random.default_rng(1)
    rv = np.exp(rng.normal(-6, 0.4, 300))
    df = pd.DataFrame({"date": d, "ticker": "A", "rv": rv, "f": rv * 0.8, "tp": d.shift(22)})
    out = C.level_control(df)
    i = 250
    closed = df["tp"] <= d[i]
    assert abs(out["c"].iloc[i] - (df["rv"][closed] / df["f"][closed]).mean()) < 1e-12
    q = df.copy()
    q.loc[q["tp"] > d[i], "rv"] *= 9.0
    assert C.level_control(q)["c"].iloc[i] == out["c"].iloc[i]  # будущие пары не входят


def _row(v, m17, rel=1.0, yb=4, p=0.01):
    return {"variant": v, "M17": m17, "rel_pct": rel, "years_better": yb, "dm_p1": p}


def _dr(vals: dict) -> pd.DataFrame:
    return pd.DataFrame([{"variant": v, "draw": j, "lag": j, "M17": x} for v, xs in vals.items() for j, x in enumerate(xs)])


def test_decide_requires_all_three_conditions_and_p_perm_formula():
    ctrl = {v: [0.60] * 20 for v in S.VARIANTS}
    rows = [_row("R1", 0.50), _row("R2", 0.51), _row("R3", 0.52), _row("CL", 0.55, rel=0)]
    out = {r["variant"]: r for r in TB.decide_rows([dict(r) for r in rows], _dr(ctrl))}
    assert out["R1"]["accepted"] and out["R1"]["p_perm"] == 1 / 21 and out["R1"]["selected"]  # простейший из принятых в пределах 0,5 %
    assert not out["R2"]["selected"] and out["R2"]["accepted"]
    bad_ctrl = {**ctrl, "R1": [0.40] * 20}  # контроль лучше варианта (k = 20): p = 21/21
    o2 = {r["variant"]: r for r in TB.decide_rows([dict(r) for r in rows], _dr(bad_ctrl))}
    assert o2["R1"]["p_perm"] == 1.0 and not o2["R1"]["accepted"] and o2["R2"]["selected"]
    r3 = [dict(r) for r in rows]
    r3[0]["M17"] = 0.56  # хуже CL (0,55)
    o3 = {r["variant"]: r for r in TB.decide_rows(r3, _dr(ctrl))}
    assert not o3["R1"]["beats_CL"] and not o3["R1"]["accepted"]
    r4 = [dict(r) for r in rows]
    r4[0]["rel_pct"] = 0.4  # правило (24): снижение < 0,5 %
    assert not {r["variant"]: r for r in TB.decide_rows(r4, _dr(ctrl))}["R1"]["accepted"]


def test_nothing_accepted_gives_no_selection():
    rows = [_row(v, 0.6, rel=-1.0, yb=1, p=0.9) for v in S.VARIANTS] + [_row("CL", 0.55, rel=0)]
    out = TB.decide_rows(rows, _dr({v: [0.5] * 20 for v in S.VARIANTS}))
    assert not any(r.get("selected") for r in out) and not any(r.get("accepted") for r in out if r["variant"] != "CL")
