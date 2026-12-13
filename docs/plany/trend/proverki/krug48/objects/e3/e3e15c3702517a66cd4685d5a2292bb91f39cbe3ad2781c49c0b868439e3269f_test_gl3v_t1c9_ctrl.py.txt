"""T1 цикл 9: I2 (вес ½), контроли CL, CM (δ̄ по 252 датам ≤ d), CU (20 лагов, B0 не сдвигается, p = (1 + k)/21), правило принятия. Мутанты ловятся."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t1c9 import c9_decide as D, c9_spec as S, c9_vars as V


def _frame(n: int = 400, k: int = 2, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=n)
    parts = [pd.DataFrame({"date": dates, "ticker": f"T{j}", "rv": np.exp(rng.normal(-6, 0.4, n)), "f": np.exp(rng.normal(-6, 0.2, n)),
                           "tp": dates + pd.offsets.BDay(22)}) for j in range(k)]
    return pd.concat(parts, ignore_index=True)


def test_weight_is_declared_half_and_mix_known_answer():
    assert S.WEIGHT == 0.5
    b = pd.DataFrame({"date": [1], "ticker": ["A"], "f": [1.0]})
    i = pd.DataFrame({"date": [1], "ticker": ["A"], "f": [np.e ** 2]})
    assert V.mix(b, i)["f"].iloc[0] == pytest.approx(np.e, rel=1e-14)
    assert V.mix(b, i, 0.6)["f"].iloc[0] != pytest.approx(np.e, rel=1e-6)  # мутант: вес ≠ ½ даёт другое число


def test_mix_refuses_misaligned_rows():
    b, i = _frame(10), _frame(10)
    with pytest.raises(AssertionError):
        V.mix(b, i.iloc[::-1].reset_index(drop=True))


def test_delta_bar_window_252_includes_own_row_below_60_is_zero_and_is_pit():
    b = _frame(400, 1)
    d = np.arange(400, dtype=float)
    bar = V.delta_bar(b, d)
    assert (bar[:59] == 0).all() and bar[59] == pytest.approx(d[:60].mean())  # < 60 дат — 0; на 60-й дате среднее по 60 датам
    assert bar[399] == pytest.approx(d[148:400].mean())  # окно 252 дат, строка d включена
    d2 = d.copy()
    d2[300:] += 1e6  # будущие δ не меняют δ̄ прошлых дат
    assert np.array_equal(V.delta_bar(b, d2)[:300], bar[:300]) and bar[300] != V.delta_bar(b, d2)[300]


def test_delta_bar_is_per_ticker():
    b = _frame(300, 2)
    d = np.where(b["ticker"] == "T0", 1.0, 5.0)
    bar = V.delta_bar(b, d)
    assert (bar[(b["ticker"] == "T0").to_numpy()][60:] == 1.0).all() and (bar[(b["ticker"] == "T1").to_numpy()][60:] == 5.0).all()


def test_cm_keeps_mean_level_and_removes_state_dependence():
    b = _frame(300, 1)
    var = b.assign(f=b["f"] * np.exp(0.4))  # постоянный сдвиг уровня 0,4
    c = V.cm(b, var)
    assert np.allclose(c["f"][:59], b["f"][:59]) and np.allclose(c["f"][60:], var["f"][60:])
    rng = np.random.default_rng(1)
    var2 = b.assign(f=b["f"] * np.exp(rng.normal(0.4, 1.0, len(b))))  # δ зависит от состояния: у CM она сглажена
    assert np.std(np.log(V.cm(b, var2)["f"][60:] / b["f"][60:])) < 0.2 * np.std(np.log(var2["f"][60:] / b["f"][60:]))


def test_cu_shifts_delta_not_b0_and_mutant_shifting_b0_is_caught():
    b = _frame(500, 2)
    var = b.assign(f=b["f"] * np.exp(0.3))
    assert np.allclose(V.cu(b, var, 300)["f"], var["f"])  # постоянная δ: сдвиг δ ничего не меняет, B0 остался на месте
    mutant = var.assign(f=np.concatenate([np.roll(var["f"].to_numpy()[ix], 300) for ix in b.groupby("ticker").indices.values()]))  # мутант: сдвинут весь ряд вместе с B0
    assert not np.allclose(mutant["f"], var["f"])
    rng = np.random.default_rng(2)
    v2 = b.assign(f=b["f"] * np.exp(rng.normal(0, 0.5, len(b))))
    d = V.delta(b, v2)
    got = np.log(V.cu(b, v2, 123)["f"] / b["f"])
    for ix in b.groupby("ticker").indices.values():
        assert np.allclose(got.to_numpy()[ix], np.roll(d[ix], 123))  # циклический сдвиг внутри бумаги


def test_cl_known_answer_constant_ratio():
    b = _frame(300, 1)
    b = b.assign(rv=2.0 * b["f"])
    c = V.cl(b)
    assert c["f"].iloc[-1] == pytest.approx(2.0 * b["f"].iloc[-1], rel=1e-12) and c["c"].iloc[0] == 1.0  # мало закрытых пар — c = 1


def test_lags_twenty_distinct_in_range_declared_seed():
    n = 1909
    lg = V.lags(n)
    assert len(lg) == len(set(lg.tolist())) == S.N_DRAWS == 20 and lg.min() >= 252 and lg.max() <= n - 252
    assert np.array_equal(lg, np.random.default_rng(20261209).choice(np.arange(252, n - 252 + 1), 20, replace=False)) and S.SEED == 20261209
    assert len(V.lags(n, 1)) == 1 and not np.array_equal(V.lags(n), V.lags(n, seed=1))


def test_p_perm_has_plus_one_and_counts_not_worse_realisations():
    x = np.array([0.5, 0.6, 0.7, 0.8])
    assert D.p_perm(x, 0.4) == (0, 1 / 5) and D.p_perm(x, 0.65) == (2, 3 / 5) and D.p_perm(x, 0.5)[0] == 1
    assert D.p_perm(np.arange(20.0), -1.0)[1] == pytest.approx(1 / 21)  # без «+1» было бы 0


def _row(v, **kw) -> dict:
    r = {"variant": v, "M17": 0.50, "M17_KL0": 0.54, "rel_pct": 7.4, "years_better": 4, "dm_p1": 0.03}
    return r | kw


def _rows(i1=None, i2=None, cl=0.54, cm=0.53) -> list:
    return [_row("I1", **(i1 or {})), _row("I2", **{"M17": 0.52, "rel_pct": 3.7} | (i2 or {})), _row("CL", M17=cl), _row("CM-I1", M17=cm), _row("CM-I2", M17=cm)]


def _draws(lo: float = 0.52) -> pd.DataFrame:
    return pd.DataFrame([{"variant": v, "M17": lo + 0.01 * j} for v in S.VARIANTS for j in range(20)])


def test_all_five_conditions_accept_and_each_one_alone_rejects():
    ok = D.decide_rows(_rows(), _draws())
    assert [r["accepted"] for r in ok[:2]] == [True, False] and next(r for r in ok if r["selected"])["variant"] == "I1"
    bad = {"(1) правило (24)": _rows(i1={"years_better": 2}), "(2) CL": _rows(cl=0.49), "(3) CM": _rows(cm=0.49)}
    for name, rows in bad.items():
        assert not D.decide_rows(rows, _draws())[0]["accepted"], name
    assert not D.decide_rows(_rows(), _draws(0.40))[0]["accepted"]  # (4) p перм. = 1/21·(1 + 20)… контроль лучше варианта: p ≥ 0,10


def test_i2_needs_to_beat_i1_and_selection_prefers_simplest_within_tie():
    rows = D.decide_rows(_rows(i1={"M17": 0.50}, i2={"M17": 0.498, "rel_pct": 7.8}, cm=0.53), _draws())
    assert rows[1]["abl_ok"] and rows[1]["accepted"] and next(r for r in rows if r["selected"])["variant"] == "I1"  # 0,50 ≤ 0,498·1,005
    rows = D.decide_rows(_rows(i1={"M17": 0.50}, i2={"M17": 0.51, "rel_pct": 5.6}), _draws())
    assert not rows[1]["abl_ok"] and not rows[1]["accepted"]  # I2 хуже I1: абляция комбинации не выполнена
    rows = D.decide_rows(_rows(i1={"M17": 0.50}, i2={"M17": 0.45, "rel_pct": 16.7}, cm=0.53), _draws())
    assert next(r for r in rows if r["selected"])["variant"] == "I2"  # I2 лучше I1 больше допуска 0,5 %


def test_rule_uses_same_thresholds_as_kal_rule_24():
    assert (evalu.REL_MIN, evalu.YEARS_MIN, evalu.P_MAX, D.P_PERM_MAX, D.TIE) == (0.5, 3, 0.10, 0.10, 0.5)
