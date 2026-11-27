"""Р3-T4P: смешивание каналов в ln F (ступень P цикла 2): известный ответ, симплекс, PIT весов, мутанты.

Мутации (копии в scratchpad): смешивание в F вместо ln F; веса по парам «закрыто + 1» (date < начала месяца); веса по всей выборке.
"""
import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t4c2_helpers import caught, mutant, perturbed, real, synth_frame

B = real("blend")
T0, T1 = pd.Timestamp("2019-07-01"), pd.Timestamp("2019-08-01")
W_LINE = "w = month_weights(y[st.train], L[st.train], sessions(fr, st.train), mode)"
MUT_MIX = ("return np.asarray(L, float) @ w", "return np.log(np.exp(np.asarray(L, float)) @ w)")
MUT_CP1 = (W_LINE, 'tr = np.flatnonzero((fr["date"] < st.start).to_numpy())\n        w = month_weights(y[tr], L[tr], sessions(fr, tr), mode)')
MUT_ALL = (W_LINE, "tr = np.arange(len(fr))\n        w = month_weights(y[tr], L[tr], sessions(fr, tr), mode)")


@pytest.fixture(scope="module")
def ctx():
    fr = synth_frame(0)
    return fr, perturbed(fr, T0, T1), B.steps_of(fr)


def _L(fr):
    return fr[["lh", "lx", "ll"]].to_numpy(float)


def _geometric(M):
    """Две постоянные прогнозные ln a, ln b с равными весами дают ln F = (ln a + ln b)/2, а не ln((a + b)/2)."""
    a, b = np.log(2.0), np.log(8.0)
    got = M.mix(np.array([[a, b]] * 3), np.array([0.5, 0.5]))
    assert np.allclose(got, np.log(4.0), atol=1e-12), f"смешивание не в ln F: {np.exp(got)} вместо 4"


def test_mix_known_answer_geometric_and_mutation_in_F_caught():
    _geometric(B)
    assert caught(_geometric, mutant("blend", MUT_MIX, tag="mix_in_F")), "смешивание в F вместо ln F не поймано"


def test_mix_refuses_weights_outside_simplex():
    for w in ([0.7, 0.7], [-0.1, 1.1], [0.5, 0.4]):
        with pytest.raises(ValueError):
            B.mix(np.zeros((2, 2)), np.array(w))


def test_walk_weights_on_simplex_equal_before_min_pool_and_sum_one(ctx):
    fr, _, st = ctx
    lf, log = B.walk_pool(fr, _L(fr), "fit", st)
    assert np.isfinite(lf).all() and len(log) == len(st)
    for r in log:
        w = np.array(r["w"])
        assert (w >= -1e-12).all() and abs(w.sum() - 1) < 1e-9
    assert log[0]["n_train"] == 0 and np.allclose(log[0]["w"], 1 / 3), "первый месяц (нет закрытых пар) обязан идти равными весами"
    assert not np.allclose(log[-1]["w"], 1 / 3), "после MIN_POOL сессий веса обучаются"
    lfe, loge = B.walk_pool(fr, _L(fr), "equal", st)
    assert all(np.allclose(r["w"], 1 / 3) for r in loge)
    assert np.allclose(lfe, _L(fr).mean(axis=1))


def test_fit_puts_most_weight_on_best_channel_after_min_pool(ctx):
    """Канал H в синтетике точнее X и L (шум 0,25 против 0,4 и 0,6): к 2021 вес H — наибольший."""
    fr, _, st = ctx
    _, log = B.walk_pool(fr, _L(fr), "fit", st)
    w = np.array(log[-1]["w"])
    assert w[0] == w.max() and w[0] > 0.5, f"вес лучшего канала {w}"


def _pit(M, ctx_, mode="fit"):
    fr, f2, st = ctx_
    rows = (fr["date"] < T1).to_numpy()
    a, _ = M.walk_pool(fr, _L(fr), mode, st)
    b, _ = M.walk_pool(f2, _L(f2), mode, st)
    assert np.array_equal(a[rows], b[rows]), "будущее (цели с t⁺ ≥ начала месяца, каналы после) меняет прогноз прошлого"


def test_pit_honest_and_equal_mode_independent_of_targets(ctx):
    _pit(B, ctx)
    fr, f2, st = ctx
    a, _ = B.walk_pool(fr, _L(fr), "equal", st)
    c = fr.assign(y=1.0)
    b, _ = B.walk_pool(c, _L(c), "equal", st)
    assert np.array_equal(a, b), "P1e не должна зависеть от целей"


@pytest.mark.parametrize("tag,m", [("closed_plus_one", MUT_CP1), ("whole_sample", MUT_ALL)])
def test_pit_mutations_caught(tag, m, ctx):
    assert caught(_pit, mutant("blend", m, tag=f"pool_{tag}"), ctx), f"{tag}: веса по будущему не пойманы"
