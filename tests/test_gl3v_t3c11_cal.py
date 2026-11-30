"""T3C11: калибровка по (24) на собственном ряде, граница dev, R2 против основы. Выбор не читает full."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t3c11 import cal, spec as S
from tests.gl3v_t3c11_helpers import caught, mutant


def _d(m17, rel=1.0, yb=4, p=0.01):
    return {"M17": m17, "rel_pct": rel, "years_better": yb, "dm_p1": p}


def test_choose_simplest_within_tie_and_kl0_when_nothing_accepted():
    ok = {"K1p": _d(0.2790), "KL1": _d(0.2785), "KL4": _d(0.2700)}
    assert cal.choose(ok, 1) == "KL4", "лучшая принятая лучше простой более чем на 0,5 % — простая не берётся"
    assert cal.choose({"K1p": _d(0.2790), "KL1": _d(0.2785)}, 1) == "K1p", "в допуске 0,5 % — простейшая в порядке CALS"
    assert cal.choose({"KL1": _d(0.27, rel=0.1), "KL2": _d(0.27, yb=2), "KL3": _d(0.27, p=0.2)}, 22) == "KL0"
    assert "K1p" not in S.CALS[22] and S.CALS[1][0] == "K1p" and evalu.TIE == 0.5


def test_mutation_choose_lowest_m17_instead_of_simplest_caught():
    ok = {"K1p": _d(0.2790), "KL1": _d(0.2785)}

    def check(mod):
        assert mod.choose(ok, 1) == "K1p"

    m = mutant("cal", ("    for v in S.CALS[h]:\n        if v in ok and ok[v][\"M17\"] <= best * (1.0 + evalu.TIE / 100.0):\n            return v\n    return \"KL0\"",
                       "    return min(ok, key=lambda v: ok[v][\"M17\"])"), tag="lowest")
    assert not caught(check, cal) and caught(check, m)


def test_assert_dev_refuses_pairs_after_2021_and_mutation_without_check_caught():
    good = pd.DataFrame({"tp": pd.to_datetime(["2021-12-31"])})
    bad = pd.DataFrame({"tp": pd.to_datetime(["2022-01-04"])})
    cal.assert_dev([good])
    with pytest.raises(AssertionError):
        cal.assert_dev([good, bad])
    with pytest.raises(AssertionError):
        cal.rows_dev([bad], None, "x", 22)


def test_k1p_needs_es_and_is_multiplier_of_previous_step():
    with pytest.raises(AssertionError):
        cal.apply("K1p", [pd.DataFrame()], None, "x", 1)
    es = pd.DataFrame({"date": pd.to_datetime(["2018-06-01"] * 4 + ["2019-06-01"] * 4), "ticker": ["A"] * 8, "rv": np.exp([0.0, 0.5, -0.5, 0.2, 0, 0, 0, 0]),
                       "f_es": np.ones(8), "step": [2018] * 4 + [2019] * 4})
    fc = pd.DataFrame({"date": pd.to_datetime(["2019-03-01", "2020-03-01"]), "ticker": ["A", "A"], "rv": [1.0, 1.0], "f": [1.0, 1.0]})
    out = cal.apply("K1p", [fc], [es], "x", 1)[0]["f"].to_numpy()
    r = np.log(es.loc[es["step"] == 2018, "rv"] + 1e-10)
    assert np.isclose(out[0], np.exp(np.var(r, ddof=1) / 2)) and out[0] > 1.0, "шаг 2019 берёт ES-остатки шага 2018"
    assert np.isclose(out[1], 1.0), "шаг 2020 берёт ES-остатки шага 2019 (нулевые) → множитель 1"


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
