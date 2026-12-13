"""Р4-T4C3: ступени A1–A6 на синтетике — известный ответ, PIT («закрыто + 1», будущее не меняет прошлое), мутанты.

Мутации: веса/поправка по парам «закрыто + 1» (все четыре вида ступеней); пороги терцилей по всей выборке; окно A3 не ограничено; медиана → среднее (A4);
A4s без блока; арифметическая форма A1 подменена геометрической.
"""
import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t4c3_helpers import T0, T1, caught, closed_plus_one, mutant, perturbed, real, steps_of, synth

SP = real("steps")
STAGES = {
    "A1": lambda m, fr, st: m.blend_walk(fr, st, fr["lh"].to_numpy(float), fr["ll"].to_numpy(float), "arith")[0],
    "A2": lambda m, fr, st: m.blend_walk(fr, st, fr["lh"].to_numpy(float), fr["ll"].to_numpy(float), "geo")[0],
    "A3a": lambda m, fr, st: m.blend_walk(fr, st, fr["lh"].to_numpy(float), fr["ll"].to_numpy(float), "geo", window=250)[0],
    "A4": lambda m, fr, st: m.shift_walk(fr, st, fr["lh"].to_numpy(float), "median")[0],
    "A6": lambda m, fr, st: m.regime_walk(fr, st, fr["lh"].to_numpy(float), fr["ll"].to_numpy(float), fr["r"].to_numpy(float))[0],
}


@pytest.fixture(scope="module")
def ctx():
    fr = synth(0)
    return fr, perturbed(fr), steps_of(fr)


def test_fit_w_known_answer_geo_and_arith():
    rng = np.random.default_rng(3)
    a, b = rng.normal(-8, 0.5, 500), rng.normal(-8, 0.5, 500)
    y_geo = np.exp(0.7 * a + 0.3 * b)
    assert abs(SP.fit_w("geo", y_geo, a, b) - 0.3) < 1e-5
    y_ar = 0.6 * np.exp(a) + 0.4 * np.exp(b)
    assert abs(SP.fit_w("arith", y_ar, a, b) - 0.4) < 1e-4, "арифметический w не найден на известном ответе"
    assert 0.0 <= SP.fit_w("arith", np.exp(a), a, b) <= 1.0


def test_mix_forms_differ_geo_vs_arith():
    a, b = np.log(2.0), np.log(8.0)
    assert np.isclose(SP.mix_geo(0.5, a, b), np.log(4.0)) and np.isclose(SP.mix_arith(0.5, a, b), np.log(5.0))


def _pit(m, name, ctx_):
    fr, f2, st = ctx_
    rows = (fr["date"] < T1).to_numpy()
    assert np.array_equal(STAGES[name](m, fr, st)[rows], STAGES[name](m, f2, st)[rows]), f"{name}: будущее меняет прогноз прошлого"


@pytest.mark.parametrize("name", sorted(STAGES))
def test_pit_honest(name, ctx):
    _pit(SP, name, ctx)


@pytest.mark.parametrize("name", sorted(STAGES))
def test_pit_closed_plus_one_caught(name, ctx):
    fr, f2, st = ctx

    def check():
        rows = (fr["date"] < T1).to_numpy()
        a = STAGES[name](SP, fr, closed_plus_one(fr, st))
        b = STAGES[name](SP, f2, closed_plus_one(f2, st))
        assert np.array_equal(a[rows], b[rows])
    assert caught(check), f"{name}: «закрыто + 1» не поймано"


def test_equal_weights_before_min_pool_and_a1e_a2e_ignore_targets(ctx):
    fr, _, st = ctx
    a, b = fr["lh"].to_numpy(float), fr["ll"].to_numpy(float)
    lf, log = SP.blend_walk(fr, st, a, b, "geo")
    assert log[0]["w"] == 0.5 and not np.isclose(log[-1]["w"], 0.5)
    e1, _ = SP.blend_walk(fr, st, a, b, "geo", equal=True)
    c = fr.assign(y=1.0)
    e2, _ = SP.blend_walk(c, st, a, b, "geo", equal=True)
    assert np.array_equal(e1, e2) and np.allclose(e1, 0.5 * (a + b)), "w = ½ не зависит от целей"


def test_window_uses_last_250_closed_sessions_only(ctx):
    """A3a: смена целей в сессиях старше 250 последних закрытых не меняет w; A2 (без окна) — меняет."""
    fr, _, st = ctx
    a, b = fr["lh"].to_numpy(float), fr["ll"].to_numpy(float)
    old = (fr["date"] < pd.Timestamp("2018-03-01")).to_numpy()
    f2 = fr.assign(y=np.where(old, fr["y"] * 7.0, fr["y"]))
    late = (fr["date"] >= pd.Timestamp("2020-06-01")).to_numpy()
    w3 = SP.blend_walk(fr, st, a, b, "geo", window=250)[0]
    w3b = SP.blend_walk(f2, st, a, b, "geo", window=250)[0]
    w2, w2b = SP.blend_walk(fr, st, a, b, "geo")[0], SP.blend_walk(f2, st, a, b, "geo")[0]
    assert np.array_equal(w3[late], w3b[late]), "A3a видит сессии старше окна"
    assert not np.array_equal(w2[late], w2b[late]), "контроль: A2 без окна должна видеть старые цели"
    m = mutant("steps", ("return tr if k is None or len(u) <= k else tr[d >= u[-k]]", "return tr"), tag="window_off")
    assert not np.array_equal(m.blend_walk(fr, st, a, b, "geo", window=250)[0][late], m.blend_walk(f2, st, a, b, "geo", window=250)[0][late]), "мутант без окна не отличим"


def test_a4_median_known_answer_and_robust_to_outliers(ctx):
    fr, _, st = ctx
    lf0 = fr["lh"].to_numpy(float)
    y = np.exp(lf0 + 0.37)
    c = fr.assign(y=y)
    out, log = SP.shift_walk(c, st, lf0, "median")
    assert np.allclose(out[-1000:], lf0[-1000:] + 0.37, atol=1e-12) and np.isclose(log[-1]["c"], 0.37)
    assert log[0]["c"] == 0.0 and np.array_equal(out[: 50], lf0[: 50]), "до MIN_CORR поправки нет"
    y2 = y.copy()
    y2[::50] *= 1e4
    out2, _ = SP.shift_walk(fr.assign(y=y2), st, lf0, "median")
    assert np.allclose(out2[-1000:], lf0[-1000:] + 0.37, atol=1e-2), "медиана обязана быть робастной к выбросам"
    m = mutant("steps", ("c = float(np.median(res[_block_rows(fr, tr)] if kind == \"block\" else res))", "c = float(np.mean(res))"), tag="mean_not_median")
    assert not np.allclose(m.shift_walk(fr.assign(y=y2), st, lf0, "median")[0][-1000:], lf0[-1000:] + 0.37, atol=1e-2), "мутант «среднее» не пойман"


def test_a4s_uses_one_closed_block_and_differs_from_a4(ctx):
    fr, _, st = ctx
    lf0 = fr["lh"].to_numpy(float)
    a4, la = SP.shift_walk(fr, st, lf0, "median")
    s4, ls = SP.shift_walk(fr, st, lf0, "block")
    assert not np.array_equal(a4, s4) and ls[-1]["c"] != la[-1]["c"]
    tr = np.flatnonzero((fr["tp"] <= pd.Timestamp("2019-12-31")).to_numpy())
    rows = SP._block_rows(fr, tr)
    assert 0 < len(np.unique(fr["date"].to_numpy()[tr][rows])) <= SP.BLOCK


def test_a5_is_identically_base_for_constant_shift(ctx):
    """S над константной поправкой возвращает ln A = c − c = 0: A5 вырождена по построению (↺ 5 карточки)."""
    fr, _, st = ctx
    lf0 = fr["lh"].to_numpy(float)
    a5, _ = SP.shift_walk(fr, st, lf0, "median", use_s=True)
    assert np.allclose(a5, lf0, atol=1e-12)
    a4, _ = SP.shift_walk(fr, st, lf0, "median")
    assert not np.allclose(a4, lf0, atol=1e-6), "контроль: A4 меняет прогноз, A5 — нет"


def test_regime_terciles_known_answer_and_threshold_pit(ctx):
    """Режим решает, какой канал точнее: нижний терциль — b, верхний — a; три веса различаются; пороги по закрытым датам."""
    fr, f2, st = ctx
    a, b = fr["lh"].to_numpy(float), fr["ll"].to_numpy(float)
    r = fr["r"].to_numpy(float)
    q1, q2 = np.nanquantile(r, [1 / 3, 2 / 3])
    g = SP.tercile_group(r, q1, q2)
    lt = np.log(fr["y"].to_numpy())
    y = np.exp(np.where(g == 0, b, np.where(g == 2, a, 0.5 * (a + b))) + 0 * lt)
    _, log = SP.regime_walk(fr.assign(y=y), st, a, b, r)
    w = np.array(log[-1]["w"])
    assert w[0] > 0.8 and w[2] < 0.2 and 0.3 < w[1] < 0.7, f"веса по режиму {w}"
    assert (SP.tercile_group(np.array([np.nan, 0.0, 5.0, -5.0]), -1.0, 1.0) == [-1, 1, 2, 0]).all()
    m = mutant("steps", ("q = tuple(np.quantile(rt[np.isfinite(rt)], [1 / 3, 2 / 3]))", "q = tuple(np.nanquantile(r, [1 / 3, 2 / 3]))"), tag="terciles_whole_sample")

    def check():
        rows = (fr["date"] < T1).to_numpy()
        assert np.array_equal(STAGES["A6"](m, fr, st)[rows], STAGES["A6"](m, f2, st)[rows])
    assert caught(check), "пороги терцилей по всей выборке не пойманы"
