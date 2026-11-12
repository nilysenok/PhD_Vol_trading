"""S-T-DATA, метки сессии: известные ответы, тождество, PIT, контроли А1/А1б (мутации T-M1…T-M4, T-M8; mutations.md T-M*)."""
import dataclasses

import numpy as np
import pytest

import test_s18_c_synth as S
import test_s18_t_data_h as H
from models_v2.s18 import c_data, c_decomp as CD

T = H.T
FIRST, SHIFT = 60, 252     # первая покрытая сессия синтетики (MIN_HIST) и сдвиг А1б


def test_lag_cols_are_previous_bars_not_next():
    G = T.lag_cols(np.arange(1.0, 8.0))
    assert np.array_equal(G[2:, 0], np.arange(2.0, 7.0)) and np.array_equal(G[2:, 1], np.arange(1.0, 6.0))
    assert np.isnan(G[0]).all() and np.isnan(G[1, 1]) and G[1, 0] == 1.0           # лага у k < j нет (не нуль и не бар из будущего)


def test_known_answer_exact_lag_process_has_zero_specific_remainder():
    g = np.random.default_rng(1)
    f = g.normal(size=53)
    r = 1.5 * f + 2.0 * np.r_[0, f[:-1]] - 1.0 * np.r_[0, 0, f[:-2]]
    x = T.lag_gain(r, f, f)
    assert x["pprime"] < 1e-12 * (r @ r) and x["ell"] == pytest.approx(r @ r - x["c"], rel=1e-10)


def test_known_answer_lagged_factor_gives_share_half_and_independent_gives_2_over_ncov_minus_1():
    g = np.random.default_rng(2)
    q1, q0 = [], []
    for _ in range(200):
        f = g.normal(size=53)
        a = T.lag_gain(np.r_[0.0, f[:-1]] + g.normal(size=53), f, f)
        b = T.lag_gain(g.normal(size=53), f, f)
        q1.append(a["ell"] / a["p"])
        q0.append(b["ell"] / b["p"])
    q1, q0 = np.array(q1), np.array(q0)
    assert 0.4 <= q1.mean() <= 0.6                                       # ожидание 0,5
    assert abs(q0.mean() - 2 / 52) <= 3 * q0.std(ddof=1) / np.sqrt(200)


def test_identity_nesting_and_oracle_with_holes_empty_and_zero_tape():
    g = np.random.default_rng(3)
    for seed in range(20):
        f, r = g.normal(size=53), g.normal(size=53)
        f[g.random(53) < 0.2] = np.nan
        x, o = T.lag_gain(r, f, f), H.oracle(r, f, f)
        rv = float(r @ r)
        assert abs(x["c"] + x["ell"] + x["pprime"] + x["u"] - rv) <= 1e-13 * rv and x["ell"] >= -1e-12 * rv
        assert abs(x["p"] - x["ell"] - x["pprime"]) <= 1e-13 * rv and x["c"] == CD.parts(r, f[:, None])["common"]
        for k in ("c", "ell", "pprime", "u", "nlag0"):
            assert x[k] == pytest.approx(o[k], rel=1e-8, abs=1e-12)
    f, r = np.full(53, np.nan), g.normal(size=53)                         # пустая лента: вся RV в u
    x = T.lag_gain(r, f, f)
    assert x["ell"] == 0 and x["pprime"] == 0 and x["u"] == pytest.approx(r @ r) and x["ncov"] == 0
    x = T.lag_gain(np.zeros(53), g.normal(size=53), g.normal(size=53))   # нулевой объём/доходность: нет NaN
    assert x["ell"] == pytest.approx(0, abs=1e-30) and np.isfinite([x["c"], x["p"], x["pprime"]]).all()
    f9 = np.full(53, np.nan)
    f9[:9] = 1.0 + g.random(9)                                            # n_cov = 9 < 10: ℓ = p′ = 0
    x = T.lag_gain(g.normal(size=53), f9, f9)
    assert x["ell"] == 0 and x["pprime"] == 0


def test_sign_of_ell_nonnegative_on_pure_noise_sessions():
    g = np.random.default_rng(4)
    for _ in range(50):
        f, r = g.normal(size=53), g.normal(size=53)
        assert T.lag_gain(r, f, f)["ell"] >= 0 and T.lag_gain(r, f, g.normal(size=53))["ell"] >= 0


def test_factor_does_not_use_sber_and_is_pit_bitwise():
    inp, s = S.make(seed=5, nd=160), 100
    f = T.factor(inp, s)
    assert "SBER" not in c_data.POOL and len(c_data.POOL) == 16 and inp.R.shape[1] == 16
    swapped = dataclasses.replace(inp, r=np.random.default_rng(0).normal(size=len(inp.r)) * 9)
    assert np.array_equal(T.factor(swapped, s), f, equal_nan=True)         # доходность SBER на фактор не влияет
    spoiled = S.corrupt(inp, s + 1, what="Rr")
    assert np.array_equal(T.factor(spoiled, s), f, equal_nan=True)         # бары сессий > s не меняют фактор s
    assert not np.array_equal(T.factor(S.corrupt(inp, s, what="R"), s), f, equal_nan=True)   # порча баров самой сессии фактор меняет
    assert np.isfinite(f).all() and abs(np.corrcoef(f, inp.R.mean(1)[inp.off[s]:inp.off[s + 1]])[0, 1]) > 0.5


def test_labels_row_equals_independent_oracle_real_lag_perm_and_shift():
    inp, lab = H.synth_inputs(), H.synth_labels()
    for s in (FIRST, 150, 330, 355):
        a, e = int(inp.off[s]), int(inp.off[s + 1])
        r, f = inp.r[a:e], T.factor(inp, s)
        row, o = lab.iloc[s], H.oracle(inp.r[a:e], f, f)
        for k, ok in (("c", "c"), ("ell", "ell"), ("pprime", "pprime"), ("u", "u")):
            assert row[k] == pytest.approx(1e4 * o[ok], rel=1e-8, abs=1e-12), (s, k)
        assert row["n_lag0"] == o["nlag0"] == (3 if np.isfinite(f).all() else o["nlag0"])
        idx = np.flatnonzero(np.isfinite(f))
        g = np.full(len(f), np.nan)
        g[idx] = f[idx][np.random.default_rng(np.random.SeedSequence([20261112, s])).permutation(len(idx))]
        c0 = H.oracle(r, f, f)["c"]
        assert row["ell_p"] == pytest.approx(1e4 * H.oracle(r, f, g)["ell"], rel=1e-8, abs=1e-12)    # f_k не тронут: P0 прежний
        assert H.oracle(r, f, g)["c"] == pytest.approx(c0, rel=1e-12)
        if s - SHIFT >= FIRST:
            fr = T.factor(inp, s - SHIFT)
            gs = np.full(len(f), np.nan)
            gs[: min(len(f), len(fr))] = fr[: len(f)]
            assert row["ell_s"] == pytest.approx(1e4 * H.oracle(r, f, gs)["ell"], rel=1e-8, abs=1e-12)


def test_labels_identity_and_a1b_nan_exactly_before_first_plus_252_no_wraparound():
    lab = H.synth_labels()
    assert (lab["ident_err"].abs() <= 1e-13).all() and (lab["ell"] >= -1e-12 * lab["rv"]).all()
    assert (lab["p"] - lab["ell"] - lab["pprime"]).abs().max() <= 1e-13 * lab["rv"].max()
    first = int(np.argmax(lab["n_cov"].to_numpy() > 0))
    assert first == FIRST
    nan = lab["ell_s"].isna().to_numpy()
    assert (nan == (np.arange(len(lab)) < first + SHIFT)).all()           # перенос (np.roll) дал бы конечные значения в начале


def test_perm_source_keeps_values_sum_of_squares_uncovered_and_seed():
    g = np.random.default_rng(6)
    f = g.normal(size=53)
    f[[3, 17, 40]] = np.nan
    p = T.perm_source(f, 77)
    cv = np.isfinite(f)
    assert (np.isfinite(p) == cv).all() and np.array_equal(np.sort(p[cv]), np.sort(f[cv]))
    assert np.square(p[cv]).sum() == pytest.approx(np.square(f[cv]).sum(), rel=1e-12)
    want = np.full(53, np.nan)
    idx = np.flatnonzero(cv)
    want[idx] = f[idx][np.random.default_rng(np.random.SeedSequence([20261112, 77])).permutation(len(idx))]
    assert np.array_equal(p, want, equal_nan=True) and not np.array_equal(p, T.perm_source(f, 78), equal_nan=True)
    r = g.normal(size=53)
    assert T.lag_gain(r, f, p)["c"] == T.lag_gain(r, f, f)["c"]           # столбец f_k у А1 не тронут (побитно)


def test_shift_source_no_wraparound_and_tail_nan():
    fr = np.arange(1.0, 48.0)
    g = T.shift_source(fr, 53)
    assert np.array_equal(g[:47], fr) and np.isnan(g[47:]).all()
    g = T.shift_source(np.arange(1.0, 60.0), 53)
    assert np.array_equal(g, np.arange(1.0, 54.0))


def test_rev_gain_known_answers():
    g = np.random.default_rng(7)
    r = g.normal(size=53)
    f = 0.7 * r
    e, f2 = T.rev_gain(r, f)
    assert abs(e) < 1e-12 * f2 and f2 == pytest.approx(f @ f)
    f = r + 2.0 * np.r_[0, r[:-1]]
    e, f2 = T.rev_gain(r, f)
    assert e > 0.1 * f2


def test_row_of_session_s_ignores_all_later_bars_bitwise():
    inp, lab, s = H.synth_inputs(), H.synth_labels(), 200
    sp = S.corrupt(inp, s + 1, what="Rr")
    row = T.label_row(sp, s, T.factor(sp, s), T.factor(sp, s - SHIFT) if s - SHIFT >= 0 else None, FIRST)
    for k in lab.columns:
        if k != "d":
            assert np.array_equal(np.float64(row[k]), np.float64(lab.iloc[s][k]), equal_nan=True), k
