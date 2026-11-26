"""T3-T: поправка уровня K1…K6 — известные ответы на синтетических остатках по шагам, K1p без текущего/будущего шага
(MT3-07, «закрыто + 1»), PIT применения, контроль к1. Реальные ряды не читаются."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t3_helpers import caught, mutant, real, world

P, E = real("post"), real("eng")
SD = {2016: 0.2, 2017: 0.3, 2018: 0.5, 2019: 0.7, 2020: 0.9, 2021: 1.1}
N = 60


def _z(rng, n):
    z = rng.normal(size=n)
    return (z - z.mean()) / z.std(ddof=1)  # среднее 0, дисперсия ddof=1 ровно 1


def es_frame(tickers=("A", "B")) -> pd.DataFrame:
    """ES-прогнозы шагов 2016…2021, f_es = 1, остатки ln RV = sd_Y·z (ddof=1-дисперсия ровно sd_Y²) на каждую бумагу."""
    rng, rows = np.random.default_rng(3), []
    for Y, sd in SD.items():
        for t in tickers:
            e = sd * _z(rng, N) * (1.0 if t == tickers[0] else 1.7)
            d = pd.bdate_range(f"{Y - 1}-01-02", periods=N)
            rows.append(pd.DataFrame({"date": d, "ticker": t, "rv": np.exp(e), "f_es": 1.0, "step": Y}))
    return pd.concat(rows, ignore_index=True)


def _e(es, Y):
    c = es[es["step"] == Y]
    return np.log(c["rv"].to_numpy() + 1e-10)


def known(kind, es, Y):
    cur = _e(es, Y)
    s2 = lambda v: np.var(v, ddof=1)
    if kind == "K1":
        return math.exp(s2(cur) / 2)
    if kind == "K1p":
        return math.exp(s2(_e(es, Y - 1)) / 2) if Y - 1 in set(es["step"]) else 1.0
    if kind == "K2":
        return math.exp((1.4826 * np.median(np.abs(cur - np.median(cur)))) ** 2 / 2)
    if kind == "K3":
        sub = np.concatenate([_e(es, y) for y in (Y - 2, Y - 1, Y) if y in set(es["step"])])
        return math.exp(s2(sub) / 2)
    if kind == "K5":
        c = es[es["step"] == Y]
        return float(np.mean(c["rv"] / c["f_es"]))
    if kind == "K6":
        return float(np.mean(np.exp(cur)))
    raise KeyError(kind)


def check_known(mod):
    es = es_frame()
    for kind in ("K1", "K1p", "K2", "K3", "K5", "K6"):
        for Y in (2017, 2019, 2021):
            got = mod.c_for(kind, es, Y)
            assert got == pytest.approx(known(kind, es, Y), rel=1e-9), f"{kind} Y={Y}: {got} вместо {known(kind, es, Y)}"
    # K4: сжатие s²_i к пулу, n0 = 50 (n_i = 60)
    cur = es[es["step"] == 2019]
    pool = np.var(_e(es, 2019), ddof=1)
    c4 = mod.c_for("K4", es, 2019)
    for t in ("A", "B"):
        e_t = np.log(cur.loc[cur["ticker"] == t, "rv"].to_numpy() + 1e-10)
        want = math.exp(((N * np.var(e_t, ddof=1) + 50 * pool) / (N + 50)) / 2)
        assert c4[t] == pytest.approx(want, rel=1e-9), f"K4 {t}"
    return True


def test_k_known_answers_and_k1p_step_rule():
    assert check_known(P)
    es = es_frame()
    assert P.c_for("K1p", es, 2016) == 1.0, "Y = первый шаг: c = 1 (нет предыдущего ES-блока)"
    assert P.c_for("K1p", es, 2019) == pytest.approx(known("K1p", es, 2019))
    assert not math.isclose(known("K1", es, 2019), known("K1p", es, 2019)), "шаги Y и Y−1 должны различаться в тестовых данных"


def test_k5_is_qlike_optimal_multiplier_analytic():
    """c* = mean(RV/F) минимизирует mean(RV/(cF) + ln c) (вывод карточки): сетка вокруг c*."""
    es = es_frame()
    c = es[es["step"] == 2019]
    r = (c["rv"] / c["f_es"]).to_numpy()
    q = lambda k: float(np.mean(r / k + np.log(k)))
    cs = P.c_for("K5", es, 2019)
    assert all(q(cs) < q(cs * m) for m in (0.9, 0.99, 1.01, 1.1))


def test_k1_equals_exp_half_sigma2_gaussian():
    """Гауссов ln RV с σ² = 0,25 и f = 1: K1 даёт exp(σ²/2) (аналитически, карточка разд. 6)."""
    d = pd.bdate_range("2018-01-02", periods=N)
    es = pd.DataFrame({"date": d, "ticker": "A", "rv": np.exp(0.5 * _z(np.random.default_rng(1), N)), "f_es": 1.0, "step": 2019})
    assert P.c_for("K1", es, 2019) == pytest.approx(math.exp(0.25 / 2), rel=1e-9)


def test_future_steps_do_not_change_c():
    """PIT: ES-остатки шагов > Y не входят ни в одну поправку шага Y."""
    es = es_frame()
    bad = es.copy()
    bad.loc[bad["step"] > 2019, "rv"] *= 50.0
    for kind in P.KINDS:
        a, b = P.c_for(kind, es, 2019), P.c_for(kind, bad, 2019)
        assert np.all(np.asarray(a) == np.asarray(b)), f"{kind}: будущий шаг меняет поправку"


def test_apply_k_multiplies_each_year_by_its_own_c():
    es = es_frame()
    d = pd.to_datetime(["2018-03-01", "2019-03-01", "2019-03-04", "2020-03-02"])
    fc = pd.DataFrame({"date": d, "ticker": ["A", "A", "B", "A"], "rv": 1.0, "f": [2.0, 3.0, 5.0, 7.0]})
    out = P.apply_k("K1", fc, es)
    want = [2 * known("K1", es, 2018), 3 * known("K1", es, 2019), 5 * known("K1", es, 2019), 7 * known("K1", es, 2020)]
    assert out["f"].to_numpy() == pytest.approx(want, rel=1e-12)
    assert fc["f"].tolist() == [2.0, 3.0, 5.0, 7.0], "apply_k не должна менять входной прогноз"
    c4 = P.apply_k("K4", fc, es)
    assert c4["f"].iloc[2] / 5.0 == pytest.approx(P.c_for("K4", es, 2019)["B"]) and c4["f"].iloc[1] / 3.0 == pytest.approx(P.c_for("K4", es, 2019)["A"])


MUT = {
    "k1p_current_step": ('es[es["step"] == Y - 1]', 'es[es["step"] == Y]'),
    "k1p_future_step": ('es[es["step"] == Y - 1]', 'es[es["step"] == Y + 1]'),
    "ddof0": ("np.var(e, ddof=1)", "np.var(e, ddof=0)"),
    "no_half": ("np.exp(_s2(e) / 2)", "np.exp(_s2(e))"),
    "mad_no_1_4826": ("(1.4826 * mad) ** 2", "(1.0 * mad) ** 2"),
    "k3_future": ('es["step"].between(Y - 2, Y)', 'es["step"].between(Y - 2, Y + 1)'),
    "k4_n0": ("50 * pool", "10 * pool"),
    "k5_inverse": ('np.mean(cur["rv"] / cur["f_es"])', 'np.mean(cur["f_es"] / cur["rv"])'),
    "k6_sign": ("np.mean(np.exp(e))", "np.mean(np.exp(-e))"),
}


@pytest.mark.parametrize("tag", sorted(MUT))
def test_k_mutant_caught(tag):
    old, new = MUT[tag]
    if tag == "ddof0":
        old, new = "float(np.var(e, ddof=1))", "float(np.var(e, ddof=0))"
    mod = mutant("post", (old, new), tag=tag)
    assert caught(check_known, mod), f"мутант {tag} не пойман"


def test_k_pit_mutant_future_caught():
    """K3 со шагом Y+1 ловится и тестом PIT (не только известным ответом)."""
    mod = mutant("post", MUT["k3_future"], tag="k3_future_pit")
    es = es_frame()
    bad = es.copy()
    bad.loc[bad["step"] > 2019, "rv"] *= 50.0
    assert mod.c_for("K3", es, 2019) != mod.c_for("K3", bad, 2019)


def test_control_k1_expanding_mean_known_answer():
    """Контроль к1: exp(среднее ln RV fit-части по бумаге), без деревьев; поправка K — по остаткам ES-блока этого контроля."""
    w = world(5, seed=4)
    pr, y = w[0], w[2]
    split = lambda p, Y: E.make_split(p, Y, E.mk())
    out = P.control_c1(pr, y, split, None, years=(2019,))
    fit, es, test, _ = split(pr, 2019)
    for t in ("AAA", "BBB", "CCC"):
        mu = y[fit][pr.loc[fit, "ticker"].to_numpy() == t].mean()
        got = out[out["ticker"] == t]["f"].to_numpy()
        assert np.allclose(got, math.exp(mu)) and len(got) == (pr.loc[test, "ticker"] == t).sum()
    assert out["date"].dt.year.eq(2019).all()
    out1 = P.control_c1(pr, y, split, "K1", years=(2019,))
    es_fr = pr.loc[es, ["date", "ticker"]].assign(rv=pr.loc[es, "y"].to_numpy(), step=2019,
                                                  f_es=np.exp(pr.loc[es, "ticker"].map(pd.Series(y[fit]).groupby(pr.loc[fit, "ticker"].to_numpy()).mean()).to_numpy()))
    assert out1["f"].to_numpy() == pytest.approx(out["f"].to_numpy() * P.c_for("K1", es_fr, 2019), rel=1e-9)
    m = mutant("post", ('mu = lr.loc[fit].groupby(pr.loc[fit, "ticker"]).mean()', 'mu = lr.loc[fit].mean() + 0 * lr.loc[fit].groupby(pr.loc[fit, "ticker"]).mean()'), tag="c1_pooled")
    assert caught(lambda: _c1_by_ticker(m, pr, y, split, fit))


def _c1_by_ticker(mod, pr, y, split, fit):
    out = mod.control_c1(pr, y, split, None, years=(2019,))
    a, b = (out[out["ticker"] == t]["f"].iloc[0] for t in ("AAA", "BBB"))
    assert a != b, "к1 обязан быть по бумаге"
