"""T3C12: калибровки КЛБ / КЛБ4 (рамки, ограничение скорости, окно, закрытые пары), выбор по (24) на собственном ряде, граница dev, R2 против основы.
Мутации: «калибровка по full» (пара учтена в день цели d вместо t⁺), «без ограничения скорости», «без рамок», «окно — весь ряд», выбор по минимуму М17."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t3c12 import cal, kalb, spec as S
from tests.gl3v_t3c12_helpers import caught, mutant

H = 5  # сессий до закрытия пары в синтетике


def frame(ratios: dict, n: int = 600, h: int = H, start: str = "2014-01-01") -> pd.DataFrame:
    """Кадр date, ticker, rv, f, tp: по бумаге — отношение y/F = ratios[ticker] (число или массив длины n); tp = дата через h строк той же бумаги."""
    d = pd.bdate_range(start, periods=n + h)
    parts = []
    for t, r in ratios.items():
        r = np.full(n + h, r, float) if np.isscalar(r) else np.asarray(r, float)
        g = pd.DataFrame({"date": d, "ticker": t, "f": 1.0, "rv": r})
        g["tp"] = g["date"].shift(-h)
        parts.append(g.iloc[:n])
    return pd.concat(parts, ignore_index=True)


def lc(df, variant="KLB", mod=kalb):
    """ln c по датам первой бумаги кадра."""
    c = mod.factor(df, variant)
    first = df["ticker"].iloc[0]
    return np.log(c[(df["ticker"] == first).to_numpy()])


def test_known_answer_unbounded_ratio_converges_to_mean_ratio_with_rate_limit():
    df = frame({"A": 1.1, "B": 1.1, "C": 1.1})
    l = lc(df)
    assert np.isclose(l[-1], np.log(1.1)), "постоянное отношение 1,1 — множитель сходится к 1,1 (среднее отношения)"
    assert np.max(np.abs(np.diff(l))) <= S.KLB_STEP + 1e-12
    first = int(np.flatnonzero(l > 0)[0])
    assert first == 24, "оценка включается на сессии 24: закрыто 3 бумаги × (24 − 5 + 1) = 60 пар (S.KLB_MIN)"
    assert np.isclose(l[first], S.KLB_STEP) and np.isclose(l[first + 1], 2 * S.KLB_STEP), "рост ровно на STEP за сессию, пока цель не достигнута"


def test_bounds_rate_limit_and_window_forgetting():
    df = frame({"A": 3.0, "B": 3.0, "C": 3.0})
    assert np.isclose(lc(df)[-1], S.KLB_B), "отношение 3 → множитель упирается в рамку exp(B)"
    r = np.r_[np.full(300, 1.2), np.full(305, 0.9)]
    df2 = frame({"A": r, "B": r, "C": r}, n=600)
    l2 = lc(df2)
    assert np.isclose(l2[-1], np.log(0.9)), "окно W забывает старое отношение: множитель сходится к новому (0,9)"
    assert np.max(np.abs(np.diff(l2))) <= S.KLB_STEP + 1e-12


def test_klb4_is_per_ticker_and_klb_is_pooled():
    df = frame({"A": 1.2, "B": 0.8})
    c4 = kalb.factor(df, "KLB4")
    ca, cb = c4[(df["ticker"] == "A").to_numpy()][-1], c4[(df["ticker"] == "B").to_numpy()][-1]
    assert np.isclose(ca, 1.2) and np.isclose(cb, 0.8)
    cp = kalb.factor(df, "KLB")
    assert np.isclose(cp[-1], 1.0) and np.allclose(cp[(df["ticker"] == "A").to_numpy()], cp[(df["ticker"] == "B").to_numpy()]), "КЛБ — один множитель на дату для всех бумаг"


@pytest.mark.parametrize("variant", S.NEW_CALS)
def _perturbed(variant, mod):
    """Факты пар с t⁺ > T утроены: множители дат ≤ T не вправе измениться (пара известна только с даты t⁺)."""
    rng = np.random.default_rng(1)
    df = frame({"A": np.exp(rng.normal(0, 0.4, 605)), "B": np.exp(rng.normal(0.1, 0.3, 605))}, n=600)
    T = df["date"].iloc[400]
    df2 = df.assign(rv=np.where(df["tp"] > T, df["rv"] * 3.0, df["rv"]))
    early = (df["date"] <= T).to_numpy()
    assert (df["tp"] > T).any() and early.any()
    assert np.array_equal(mod.factor(df, variant)[early], mod.factor(df2, variant)[early]), "множитель даты ≤ T зависит от пар с t⁺ > T"


@pytest.mark.parametrize("variant", S.NEW_CALS)
def test_pit_future_targets_do_not_change_past_factors(variant):
    _perturbed(variant, kalb)


@pytest.mark.parametrize("variant", S.NEW_CALS)
def test_mutation_future_pairs_by_date_of_forecast_caught(variant):
    """«Калибровка по full»: пара учтена в день её цели d (а не t⁺) — множитель видит будущее; PIT-проверка обязана падать."""
    m = mutant("kalb", ("    ktp = np.searchsorted(grid, tp)\n", "    ktp = np.searchsorted(grid, d)\n"), tag="future")
    assert not caught(_perturbed, variant, kalb) and caught(_perturbed, variant, m)


def test_mutation_no_rate_limit_caught():
    df = frame({"A": 3.0, "B": 3.0, "C": 3.0})

    def check(mod):
        assert np.max(np.abs(np.diff(lc(df, mod=mod)))) <= S.KLB_STEP + 1e-12

    m = mutant("kalb", ("        prev += min(max(tgt[i] - prev, -step), step)\n", "        prev = tgt[i]\n"), tag="nolimit")
    assert not caught(check, kalb) and caught(check, m)


def test_mutation_no_bounds_caught():
    df = frame({"A": 3.0, "B": 3.0, "C": 3.0})

    def check(mod):
        assert np.max(np.abs(lc(df, mod=mod))) <= S.KLB_B + 1e-12

    m = mutant("kalb", ("    tgt = np.clip(np.log(np.maximum(m, 1e-300)), -b, b)\n", "    tgt = np.log(np.maximum(m, 1e-300))\n"), tag="nobound")
    assert not caught(check, kalb) and caught(check, m)


def test_mutation_window_is_whole_series_caught():
    r = np.r_[np.full(300, 1.2), np.full(305, 0.9)]
    df = frame({"A": r, "B": r, "C": r}, n=600)

    def check(mod):
        assert np.isclose(lc(df, mod=mod)[-1], np.log(0.9))

    m = mutant("kalb", ("    lo = np.maximum(k + 1 - w, 0)\n", "    lo = np.zeros_like(k)\n"), tag="expanding")
    assert not caught(check, kalb) and caught(check, m)


def test_calibrate_multiplies_f_and_refuses_twice():
    df = frame({"A": 1.1, "B": 1.1})
    out = kalb.calibrate(df, "KLB")
    assert np.allclose(out["f"], kalb.factor(df, "KLB")) and out.attrs["kal"] == "KLB"
    with pytest.raises(ValueError):
        kalb.calibrate(out, "KLB4")
    with pytest.raises(ValueError):
        kalb.factor(df, "KL1")


def test_apply_dispatch_klb_and_kl0():
    df = frame({"A": 1.1, "B": 1.1})
    assert cal.apply("KL0", [df], None, "x", 22)[0] is df
    out = cal.apply("KLB", [df], None, "x", 22)[0]
    assert np.allclose(out["f"], kalb.factor(df, "KLB")) and not np.allclose(out["f"], df["f"])

    def check(mod):
        assert not np.allclose(mod.apply("KLB", [df], None, "x", 22)[0]["f"], df["f"])

    m = mutant("cal", ("    if variant in S.NEW_CALS:\n        return [kalb.calibrate(r, variant) for r in raw]\n", "    if variant in S.NEW_CALS:\n        return raw\n"), tag="dispatch")
    assert not caught(check, cal) and caught(check, m)


def _d(m17, rel=1.0, yb=4, p=0.01):
    return {"M17": m17, "rel_pct": rel, "years_better": yb, "dm_p1": p}


def test_choose_simplest_within_tie_new_cals_last_and_kl0_when_nothing_accepted():
    order = S.cals("F22")
    assert order[-2:] == S.NEW_CALS and S.cals("K22") == S.NEW_CALS and S.cals("K1")[0] == "K1p" and "K1p" not in S.cals("F22")
    ok = {"KL1": _d(0.5300), "KLB": _d(0.5290)}
    assert cal.choose(ok, order) == "KL1", "в допуске 0,5 % — простейшая в порядке списка"
    assert cal.choose({"KL1": _d(0.5300), "KLB": _d(0.5000)}, order) == "KLB", "лучшая принятая лучше простой более чем на 0,5 %"
    assert cal.choose({"KL1": _d(0.5, rel=0.1), "KLB": _d(0.5, yb=2), "KLB4": _d(0.5, p=0.2)}, order) == "KL0"
    assert evalu.TIE == 0.5


def test_mutation_choose_lowest_m17_instead_of_simplest_caught():
    order = S.cals("F22")
    ok = {"KL1": _d(0.5300), "KLB": _d(0.5290)}

    def check(mod):
        assert mod.choose(ok, order) == "KL1"

    m = mutant("cal", ("    for v in order:\n        if v in ok and ok[v][\"M17\"] <= best * (1.0 + evalu.TIE / 100.0):\n            return v\n    return \"KL0\"",
                       "    return min(ok, key=lambda v: ok[v][\"M17\"])"), tag="lowest")
    assert not caught(check, cal) and caught(check, m)


def test_assert_dev_refuses_pairs_after_2021_and_rows_dev_uses_it():
    good = pd.DataFrame({"tp": pd.to_datetime(["2021-12-31"])})
    bad = pd.DataFrame({"tp": pd.to_datetime(["2022-01-04"])})
    cal.assert_dev([good])
    with pytest.raises(AssertionError):
        cal.assert_dev([good, bad])
    with pytest.raises(AssertionError):
        cal.rows_dev([bad], None, "x", "F22")

    def check(mod):
        mod.assert_dev([bad])

    m = mutant("cal", ("    assert not any(late), f\"в кадрах выбора есть пары с t⁺ > 31.12.2021: {late}\"\n", "    pass\n"), tag="nodev")
    assert caught(check, cal) is True and not caught(check, m)


def test_k1p_needs_es():
    with pytest.raises(AssertionError):
        cal.apply("K1p", [pd.DataFrame()], None, "x", 1)


def test_r2_known_answer_better_candidate_and_swapped_roles():
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2017-01-02", "2021-12-31")
    mk = lambda sd, sg: pd.concat([pd.DataFrame({"date": d, "ticker": t, "rv": np.exp(rng.normal(size=len(d)) * 0.0 - 5), "f": np.exp(-5 + np.random.default_rng(sd + i).normal(size=len(d)) * sg),
                                                 "tp": d + pd.offsets.BDay(1)}) for i, t in enumerate(("A", "B", "C"))], ignore_index=True)
    base = [mk(s, 0.6) for s in S.SEEDS]
    cand = [mk(s + 100, 0.2) for s in S.SEEDS]
    m, ok = cal.r2(base, cand, 1)
    assert m["gain_pct"] > 1 and m["years_better"] == 5 and m["tickers_better"] == 3 and ok is False, "бумаг лучше 3 < 10 → R2 не пройдена"
    m2, _ = cal.r2(cand, base, 1)
    assert m2["gain_pct"] < 0
