"""T1 цикл 6: контроли CL и CS (сдвиг режима), правило принятия — известный ответ и мутанты."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t1c6 import c6_calc as C, c6_tables as TB
from tests.test_gl3v_t1c6_calc import make


def _loss(df: pd.DataFrame, c: np.ndarray) -> float:
    return float(np.mean(evalq.qlike(df["rv"].to_numpy(), df["f"].to_numpy() * c)))


def test_lags_distinct_in_range_and_deterministic():
    lg = C.lags(1250)
    assert len(set(lg)) == C.N_DRAWS == len(lg) and lg.min() >= 252 and lg.max() <= 1250 - 252
    assert np.array_equal(lg, C.lags(1250)) and C.SEED == 20261201


def test_shifted_is_cyclic_roll_keeps_values_and_lag_zero_is_identity():
    z = pd.Series(np.arange(10.0), index=pd.bdate_range("2017-01-02", periods=10))
    s = C.shifted(z, 3)
    assert s.iloc[0] == 3.0 and s.iloc[-1] == 2.0 and sorted(s) == sorted(z)
    assert C.shifted(z, 0).equals(z)


def test_regime_beats_all_shifted_placebos_when_effect_exists():
    df, z = make(n=1500)
    hyp = _loss(df, C.factor(df, z, 3))
    plc = [_loss(df, C.factor(df, C.shifted(z, lag), 3)) for lag in C.lags(len(z), 8)]
    assert hyp < min(plc) and hyp < _loss(df, C.common_c(df))


def test_regime_not_better_than_placebo_median_without_effect():
    df, z = make(n=1500, effect=False)
    hyp = _loss(df, C.factor(df, z, 3))
    plc = [_loss(df, C.factor(df, C.shifted(z, lag), 3)) for lag in C.lags(len(z), 8)]
    assert hyp >= np.median(plc) * 0.995


def _row(v: str, m17: float, rel: float, yrs: int, p: float) -> dict:
    return {"variant": v, "M17": m17, "rel_pct": rel, "years_better": yrs, "dm_p1": p}


def _draws(v: str, vals) -> pd.DataFrame:
    return pd.DataFrame({"variant": v, "draw": range(len(vals)), "M17": vals})


def _dr(**kw) -> pd.DataFrame:
    return pd.concat([_draws(v, x) for v, x in kw.items()], ignore_index=True)


GOOD = dict(R3=[0.60] * 20, R1=[0.60] * 20, R2=[0.60] * 20)


def test_rule_accepts_and_picks_simplest_within_tie():
    rows = [_row("R3", 0.500, 6.0, 4, 0.05), _row("R1", 0.498, 6.4, 4, 0.04), _row("R2", 0.400, 9.0, 4, 0.01), _row("CL", 0.55, 1, 2, 0.3)]
    out = {r["variant"]: r for r in TB.decide_rows(rows, _dr(**GOOD))}
    assert all(out[v]["accepted"] for v in C.VARIANTS) and out["R2"]["selected"] and not out["R3"]["selected"]  # R2 лучше R3 более чем на 0,5 %
    rows = [_row("R3", 0.500, 6.0, 4, 0.05), _row("R1", 0.498, 6.4, 4, 0.04), _row("R2", 0.499, 6.2, 4, 0.01), _row("CL", 0.55, 1, 2, 0.3)]
    out = {r["variant"]: r for r in TB.decide_rows(rows, _dr(**GOOD))}
    assert out["R3"]["selected"]  # разница ≤ 0,5 % — берётся самый простой


def test_rule_needs_all_three_conditions():
    base = lambda: [_row("R3", 0.500, 6.0, 4, 0.05), _row("R1", 0.9, -1, 0, 0.9), _row("R2", 0.9, -1, 0, 0.9), _row("CL", 0.55, 1, 2, 0.3)]
    assert next(r for r in TB.decide_rows(base(), _dr(**GOOD)) if r["variant"] == "R3")["accepted"]
    worse_than_cl = base()
    worse_than_cl[3]["M17"] = 0.45  # контроль CL лучше варианта
    assert not next(r for r in TB.decide_rows(worse_than_cl, _dr(**GOOD)) if r["variant"] == "R3")["accepted"]
    bad_perm = dict(GOOD, R3=[0.40] * 20)  # плацебо лучше варианта: p по перестановкам = 1
    out = TB.decide_rows(base(), _dr(**bad_perm))
    assert not next(r for r in out if r["variant"] == "R3")["accepted"] and not any(r["selected"] for r in out)
    r24 = base()
    r24[0]["years_better"] = 2  # правило (24): лет лучше < 3
    assert not next(r for r in TB.decide_rows(r24, _dr(**GOOD)) if r["variant"] == "R3")["accepted"]


def test_perm_p_value_formula_one_of_21():
    rows = [_row("R3", 0.5, 6.0, 4, 0.05), _row("CL", 0.55, 1, 2, 0.3)]
    r = TB.decide_rows(rows, _dr(R3=[0.6] * 19 + [0.49]))[0]
    assert r["k_le"] == 1 and abs(r["p_perm"] - 2 / 21) < 1e-12 and r["perm_ok"]
    r = TB.decide_rows([_row("R3", 0.5, 6.0, 4, 0.05), _row("CL", 0.55, 1, 2, 0.3)], _dr(R3=[0.6] * 18 + [0.49, 0.49]))[0]
    assert r["k_le"] == 2 and not r["perm_ok"]


def test_mutant_perm_condition_dropped_is_caught(monkeypatch):
    rows = [_row("R3", 0.5, 6.0, 4, 0.05), _row("CL", 0.55, 1, 2, 0.3)]
    monkeypatch.setattr(TB, "P_PERM_MAX", 2.0)  # мутант: условие по перестановкам снято
    assert TB.decide_rows(rows, _dr(R3=[0.4] * 20))[0]["accepted"]
    monkeypatch.undo()
    rows = [_row("R3", 0.5, 6.0, 4, 0.05), _row("CL", 0.55, 1, 2, 0.3)]
    assert not TB.decide_rows(rows, _dr(R3=[0.4] * 20))[0]["accepted"]
