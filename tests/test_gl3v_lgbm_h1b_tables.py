"""В3-H1B: таблицы. Известный ответ, перепутанный знак, граница порога, ансамбль ½, выбор цепочки; мутанты ловятся. Синтетика, без реальных данных."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h1b import render, tables

TICK = [f"T{i:02d}" for i in range(17)]


def _series(x0, seed=0):
    """ln(f/rv) = x0 (число или {год: x0}); QLIKE строки = exp(−x) + x − 1."""
    d = pd.bdate_range("2017-02-01", "2021-12-28")
    df = pd.DataFrame([(x, t) for t in TICK for x in d], columns=["date", "ticker"])
    df["rv"] = np.exp(np.random.default_rng(0).normal(-8, 0.3, len(df)))
    x = df["date"].dt.year.map(x0).to_numpy() if isinstance(x0, dict) else x0
    df["f"] = df["rv"] * np.exp(x + 0.02 * np.random.default_rng(seed).normal(size=len(df)))
    return df


def _vr(chain_x, tr_x, base_x=0.5, p=0.04):
    base, chain, cand = ({s: _series(base_x, s) for s in (42, 43, 44)}, {s: _series(chain_x, s) for s in (42, 43, 44)}, {s: _series(tr_x, s) for s in (42, 43, 44)})
    return tables.version_row("BOTH+TR", base, chain, cand, p)


def test_version_row_accepts_clear_improvement_and_known_gain_signs():
    r = _vr(0.3, 0.1)
    assert r["gain"] > r["gain_chain"] > 0.3 and all(v is True for v in r["cond"].values())
    rev = _vr(0.1, 0.3)  # TR хуже своей цепочки — знак минус, добавка и (ж) не выполнены
    assert rev["gain_chain"] < 0 and rev["cond"]["add"] is False and rev["cond"]["zh"] is False


def test_add_threshold_boundary():
    r = _vr(0.30, 0.30)  # то же качество — добавки нет, (ж) не выполнено (лучше — строго)
    assert abs(r["gain_chain"]) < 1e-9 and r["cond"]["add"] is False and r["cond"]["zh"] is False
    rows = [_vr(0.30, 0.30 - k * 0.001) for k in range(11)]  # добавка растёт от 0 до ≈0,6 %: порог 0,3 % переходится
    assert all(x["cond"]["add"] == (x["gain_chain"] >= tables.THR_ADD) for x in rows) and {x["cond"]["add"] for x in rows} == {True, False}


def test_zh_fails_when_2020_worse_than_chain_by_more_than_1_5_percent():
    years = {2017: 0.1, 2018: 0.1, 2019: 0.1, 2020: 0.6, 2021: 0.1}  # 2020 хуже
    r = _vr(0.3, years)
    assert r["year_gain_chain"][3] < -1.5 and r["cond"]["zh"] is False


def test_e_is_inherited_none_means_not_accepted():
    r = _vr(0.3, 0.1, p=None)
    assert r["cond"]["e"] is None and not tables.accepted(r)


def _row(m17, gain, ok=True, add=True):
    c = {k: True for k in "abvgd"} | {"e": True, "add": add, "zh": ok}
    return {"m17": m17, "gain": gain, "cond": c}


def test_pick_best_prefers_lower_m17_among_accepted_and_gate():
    b = {"chain": _row(0.270, 2.9), "tr": _row(0.268, 3.6), "ens": _row(0.269, 3.2, add=False)}
    p = tables.pick_best(b)
    assert p["name"].startswith("+ TR") and p["gate"] is True and set(p["all"]) == {"цепочка", "+ TR (H1-4)"}  # ансамбль без добавки не берётся
    b["tr"] = _row(0.268, 3.6, ok=False)  # (ж) не выполнено — TR не берётся
    assert tables.pick_best(b)["name"] == "цепочка"
    b["chain"] = _row(0.275, 1.2)  # ворота 1,5 % не проходят
    assert tables.pick_best(b)["gate"] is False


def test_ensemble_is_half_log_mean_and_keys_must_match():
    a, b = {42: _series(0.4)}, {42: _series(0.2)}
    e = tables.ensemble(a, b)[42]
    assert np.allclose(np.log(e["f"] / e["rv"]), 0.3, atol=0.2) and np.allclose(np.log(e["f"]), 0.5 * np.log(a[42]["f"]) + 0.5 * np.log(b[42]["f"]))
    assert not np.allclose(np.log(e["f"]), np.log(b[42]["f"]))  # мутант «вес TR = 1»
    with pytest.raises(RuntimeError):
        tables.ensemble(a, {42: b[42].iloc[::-1].iloc[:-3]})


def test_dmax_known_answer_and_key_mismatch():
    a = _series(0.0).iloc[:50]
    assert tables._dmax(a, a.assign(f=a["f"] * np.exp(0.01)), "f", ["ticker", "date"]) == pytest.approx(0.01)
    with pytest.raises(RuntimeError):
        tables._dmax(a, a.iloc[1:], "f", ["ticker", "date"])


def test_render_verdicts_and_row_order():
    ok, bad = _row(0.27, 2.0), _row(0.27, 2.0, ok=False)
    assert "берётся" in render.verdict({"cfg": "BOTH+TR", "cond": ok["cond"], "gain": 2.0}) and "не берётся" in render.verdict({"cfg": "BOTH+TR", "cond": bad["cond"], "gain": 2.0})
    assert "открыты" in render.verdict({"cfg": "BOTH", "cond": ok["cond"], "gain": 1.6}) and "не открыты" in render.verdict({"cfg": "VOL", "cond": ok["cond"], "gain": 1.4})
    assert "отклонена" in render.verdict({"cfg": "RNG", "cond": {"e": False}, "gain": 2.0})
    assert list(render.NAMES.values())[:5] == ["+ оба", "+ оба + TR", "+ объём", "+ объём + TR", "+ диапазон (контроль е)"]
