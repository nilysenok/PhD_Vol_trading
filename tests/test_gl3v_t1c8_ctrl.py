"""T1 цикл 8: контроли CL и CU (сдвиг множителя / только добавленных столбцов), лаги, правило принятия на известном ответе."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1c8 import c8_calc as C, c8_level as LV, c8_spec as S, c8_tables as TB

def frame(seed: int = 3, n: int = 420, lag: int = 22) -> pd.DataFrame:
    """Одна бумага: y = F·exp(e), t⁺ — дата на `lag` сессий позже (без импорта из соседнего теста: класс № 70)."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2017-01-02", periods=n)
    f = np.exp(rng.normal(-6, 0.3, n))
    df = pd.DataFrame({"date": d, "ticker": "A", "rv": f * np.exp(rng.normal(-0.2, 0.7, n)), "f": f, "tp": list(d[lag:]) + [pd.NaT] * lag})
    return df.iloc[: n - lag].reset_index(drop=True)


def test_lags_are_20_distinct_within_margins_and_deterministic():
    a = C.lags(1900)
    assert len(a) == len(set(a.tolist())) == 20 and a.min() >= 252 and a.max() <= 1900 - 252
    assert (a == C.lags(1900)).all() and not (a == C.lags(1900, seed=1)).all() and S.SEED == 20261203


def test_shift_cols_moves_only_added_columns_keeps_multiset_and_b0_columns():
    rng = np.random.default_rng(0)
    n = 40
    Z = rng.normal(size=(2 * n, C.B0_COLS + 2))
    tk = np.array(["A"] * n + ["B"] * n)
    out = C.shift_cols(Z, tk, np.ones(2 * n, bool), 7)
    assert np.array_equal(out[:, : C.B0_COLS], Z[:, : C.B0_COLS])  # B0-столбцы (наклоны d, w, m, скачки) не тронуты
    for t in ("A", "B"):
        m = tk == t
        assert np.array_equal(np.sort(out[m, C.B0_COLS]), np.sort(Z[m, C.B0_COLS]))  # распределение в бумаге сохранено
    assert np.array_equal(out[:n, C.B0_COLS], np.roll(Z[:n, C.B0_COLS], 7)) and not np.array_equal(out[:, C.B0_COLS:], Z[:, C.B0_COLS:])
    assert np.array_equal(C.shift_cols(Z, tk, np.ones(2 * n, bool), 0), Z)  # лаг 0 — исходный ряд


def test_shift_cols_skips_rows_with_incomplete_windows():
    Z = np.arange(10.0 * (C.B0_COLS + 1)).reshape(10, C.B0_COLS + 1)
    ok = np.array([False] * 3 + [True] * 7)
    out = C.shift_cols(Z, np.array(["A"] * 10), ok, 2)
    assert np.array_equal(out[:3], Z[:3])


def test_level_shift_control_rolls_multiplier_by_dates_keeping_distribution():
    df = frame()
    c = LV.factor(df, "var", 100)
    out = LV.shifted(df, c, 30)
    assert np.allclose(out["f"], df["f"] * out["c"])
    assert np.allclose(out["c"].to_numpy()[30:], c[:-30])  # множитель даты — множитель даты на 30 сессий раньше
    assert np.allclose(np.sort(out["c"]), np.sort(c))  # распределение сохранено
    assert np.allclose(LV.shifted(df, c, 0)["c"], c)  # лаг 0 — исходный множитель


def test_level_control_cl_is_pit_common_multiplier():
    df = frame(n=420)
    out = TB.level_control(df)
    i = 380
    closed = df["tp"] <= df["date"].iloc[i]
    assert abs(out["c"].iloc[i] - (df["rv"][closed] / df["f"][closed]).mean()) < 1e-12  # КЛ3: среднее y/F по закрытым парам
    q = df.copy()
    q.loc[q["tp"] > df["date"].iloc[i], "rv"] *= 9.0
    assert TB.level_control(q)["c"].iloc[i] == out["c"].iloc[i]


def _row(v, m17, rel=1.0, yb=4, p=0.01):
    return {"variant": v, "M17": m17, "rel_pct": rel, "years_better": yb, "dm_p1": p}


def _dr(vals: dict) -> pd.DataFrame:
    return pd.DataFrame([{"variant": v, "draw": j, "lag": j, "M17": x} for v, xs in vals.items() for j, x in enumerate(xs)])


def _rows(**m):
    base = {"A1": 0.50, "A2": 0.505, "V1": 0.51, "B1": 0.512, "V2": 0.52, "G1": 0.53}  # G1 по умолчанию не лучше V2 (абляция окна не пройдена)
    base |= m
    return [_row(v, base[v]) for v in S.VARIANTS] + [_row("CL", 0.55, rel=0)]


def test_decide_requires_all_conditions_and_p_perm_formula():
    ctrl = {v: [0.60] * 20 for v in S.VARIANTS}
    out = {r["variant"]: r for r in TB.decide_rows(_rows(), _dr(ctrl))}
    assert out["A1"]["accepted"] and out["A1"]["p_perm"] == 1 / 21 and out["A1"]["selected"]  # простейший из принятых в пределах 0,5 %
    assert out["V2"]["accepted"] and not out["V2"]["selected"]
    o2 = {r["variant"]: r for r in TB.decide_rows(_rows(), _dr({**ctrl, "A1": [0.40] * 20}))}  # контроль лучше варианта: k = 20, p = 21/21
    assert o2["A1"]["p_perm"] == 1.0 and not o2["A1"]["accepted"] and o2["A2"]["selected"]
    o3 = {r["variant"]: r for r in TB.decide_rows(_rows(A1=0.56), _dr(ctrl))}  # хуже CL (0,55)
    assert not o3["A1"]["beats_CL"] and not o3["A1"]["accepted"]
    r4 = _rows()
    r4[0]["rel_pct"] = 0.4  # правило (24): снижение < 0,5 %
    assert not {r["variant"]: r for r in TB.decide_rows(r4, _dr(ctrl))}["A1"]["accepted"]


def test_g1_needs_to_beat_v2_ablation_and_window_cannot_be_accepted_alone():
    ctrl = {v: [0.60] * 20 for v in S.VARIANTS}
    out = {r["variant"]: r for r in TB.decide_rows(_rows(G1=0.52, V2=0.52), _dr(ctrl))}  # G1 не лучше V2
    assert out["V2"]["accepted"] and not out["G1"]["abl_ok"] and not out["G1"]["accepted"]
    out = {r["variant"]: r for r in TB.decide_rows(_rows(G1=0.51, V2=0.52), _dr(ctrl))}
    assert out["G1"]["abl_ok"] and out["G1"]["accepted"]


def test_nothing_accepted_gives_no_selection():
    rows = [_row(v, 0.6, rel=-1.0, yb=1, p=0.9) for v in S.VARIANTS] + [_row("CL", 0.55, rel=0)]
    out = TB.decide_rows(rows, _dr({v: [0.5] * 20 for v in S.VARIANTS}))
    assert not any(r.get("selected") for r in out) and not any(r.get("accepted") for r in out if r["variant"] != "CL")
