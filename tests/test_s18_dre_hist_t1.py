"""Тестировщик HT, G1: таблица 1 — известный ответ на синтетике (оракулы на numpy/math, не код под тестом).
Мутанты: знак Δ, база процента, Холм N = строки / N программы в семействе (а), выброшенная/добавленная дата, пропуск добавки к бустингу."""
import math

import numpy as np
import pytest

import s18_dre_helpers as X

N_PROG = 1091
BASES = (X.HT.W9, X.HT.DRR, "K1", "K2", "K3")


@pytest.fixture(scope="module")
def case():
    ls, tp, act = X.syn(1)
    return ls, tp, X.HT.t1(ls, tp, N_PROG)


def test_five_rows_in_order_with_all_dates(case):
    ls, tp, t1 = case
    assert list(t1["base"]) == list(BASES) and (t1["n"] == len(tp)).all()
    assert (t1["N"] == N_PROG).all() and str(t1["first"].iloc[0]) == str(tp[0].date()) and str(t1["last"].iloc[0]) == str(tp[-1].date())


def test_qlike_delta_abs_and_pct_known_answer(case):
    ls, tp, t1 = case
    for o in t1.itertuples():
        a, b = ls[X.HT.DRE], ls[o.base]
        assert o.qlike_dre == pytest.approx(a.mean(), rel=1e-12) and o.qlike_base == pytest.approx(b.mean(), rel=1e-12)
        assert o.delta_abs == pytest.approx((a - b).mean(), rel=1e-10)
        assert o.delta_pct == pytest.approx(100 * (a.mean() - b.mean()) / b.mean(), rel=1e-10)   # база процента — Q базы (не DRe)
        assert o.delta_pct == pytest.approx(100 * o.delta_abs / o.qlike_base, rel=1e-10)


def test_sign_dre_better_is_negative_and_p_small(case):
    ls, tp, t1 = case
    k = t1.set_index("base")
    assert k.loc["K1", "delta_pct"] < -10 and k.loc["K1", "p_dm"] < 1e-6 and k.loc["K2", "delta_pct"] < 0 < k.loc["K2", "A_pp"]


def test_dm_p_value_own_newey_west(case):
    ls, tp, t1 = case
    for o in t1.itertuples():
        assert o.lag == X.nw_var(ls[X.HT.DRE] - ls[o.base])[1] == 5
        assert o.p_dm == pytest.approx(X.nw_p(ls[X.HT.DRE], ls[o.base]), rel=1e-9)


def test_interval_and_boot_p_from_same_bootstrap(case):
    ls, tp, t1 = case
    idx = X.S.idx_for(len(tp))
    for o in t1.itertuples():
        d = ls[X.HT.DRE] - ls[o.base]
        bm, q = d[idx].mean(axis=1), ls[o.base].mean()
        assert (o.lo90_pct, o.hi90_pct) == pytest.approx((100 * np.percentile(bm, 5) / q, 100 * np.percentile(bm, 95) / q), rel=1e-10)
        assert o.lo90_pct < o.delta_pct < o.hi90_pct and o.p_boot == pytest.approx((np.sum(bm >= 0) + 1) / (len(bm) + 1))


def test_holm_inside_five_hand_computed_and_not_program_n(case):
    ls, tp, t1 = case
    want = X.holm(list(t1["p_dm"]), 5)
    assert list(t1["p_holm5"]) == pytest.approx(want, rel=1e-12)
    n_rows = X.holm(list(t1["p_dm"]), len(tp))
    assert not np.allclose(t1["p_holm5"], n_rows) and not np.allclose(t1["p_holm5"], X.holm(list(t1["p_dm"]), N_PROG))
    assert list(t1["p_holm5"]) == pytest.approx(want) and (t1["p_holm5"] >= t1["p_dm"]).all()


def test_program_n_family_min_one_n_p_and_labels(case):
    ls, tp, t1 = case
    assert list(t1["p_N"]) == pytest.approx([min(1.0, N_PROG * p) for p in t1["p_dm"]], rel=1e-12)
    assert (t1["p_N"] > t1["p_holm5"]).all() or (t1["p_N"] == 1.0).any()
    assert all("5 сравнений" in s for s in t1["family_a"]) and all(("n = %d" % N_PROG) in s and "S.W15.DR.registered" in s for s in t1["family_b"])
    assert X.HT.t1(*case[:2], 7)["p_N"].iloc[0] == pytest.approx(min(1.0, 7 * t1["p_dm"].iloc[0]))   # N берётся параметром, не константой


def test_program_n_p_is_clipped_at_one_when_dre_is_worse():
    ls, tp, _ = X.syn(11)
    ls[X.HT.DRE] = ls[X.HT.W9] * (1.05 + 0.02 * np.random.default_rng(3).standard_normal(len(tp)))
    t = X.HT.t1(ls, tp, N_PROG).set_index("base")
    assert t.loc[X.HT.W9, "p_dm"] > 0.99 and t.loc[X.HT.W9, "p_N"] == 1.0 and t.loc[X.HT.W9, "p_holm5"] <= 1.0
    assert (t["p_N"] <= 1.0).all() and (t["p_holm5"] <= 1.0).all() and t.loc[X.HT.W9, "delta_pct"] > 0


def test_additions_to_boosting_known_answer(case):
    ls, tp, t1 = case
    k = t1.set_index("base")
    qw, qd = ls[X.HT.W9].mean(), ls[X.HT.DRE].mean()
    for b in ("K2", "K3"):
        assert k.loc[b, "A_pp"] == pytest.approx(100 * (qw - qd) / ls[b].mean(), rel=1e-10)
        assert k.loc[b, "A_lo90"] < k.loc[b, "A_pp"] < k.loc[b, "A_hi90"]
        idx = X.S.idx_for(len(tp))                                   # один idx для W9, DRe, бустинга (как в W15)
        ab = 100 * (ls[X.HT.W9][idx].mean(1) - ls[X.HT.DRE][idx].mean(1)) / ls[b][idx].mean(1)
        assert (k.loc[b, "A_lo90"], k.loc[b, "A_hi90"]) == pytest.approx((np.percentile(ab, 5), np.percentile(ab, 95)), rel=1e-10)
    assert k.loc[[X.HT.W9, X.HT.DRR, "K1"], "A_pp"].isna().all()


def test_dropped_date_changes_everything_and_n_counts_all(case):
    ls, tp, t1 = case
    cut = X.HT.t1({k: v[1:] for k, v in ls.items()}, tp[1:], N_PROG)
    assert (cut["n"] == len(tp) - 1).all() and not np.allclose(cut["delta_abs"], t1["delta_abs"])


def test_known_exact_answer_constant_ratio():
    """DRe = 0,9·K для всех дат: Δ % = −10 точно у каждой базы (база процента — Q базы)."""
    ls, tp, _ = X.syn(2)
    ls[X.HT.DRE] = 0.9 * ls["K1"]
    ls["K2"], ls["K3"], ls[X.HT.W9], ls[X.HT.DRR] = ls["K1"].copy(), ls["K1"].copy(), ls["K1"].copy(), ls["K1"].copy()
    t = X.HT.t1(ls, tp, N_PROG)
    assert list(t["delta_pct"]) == pytest.approx([-10.0] * 5, abs=1e-9) and list(t["A_pp"].dropna()) == pytest.approx([10.0, 10.0], abs=1e-9)
    assert math.isclose(t["delta_abs"].iloc[0], -0.1 * ls["K1"].mean(), rel_tol=1e-12)
