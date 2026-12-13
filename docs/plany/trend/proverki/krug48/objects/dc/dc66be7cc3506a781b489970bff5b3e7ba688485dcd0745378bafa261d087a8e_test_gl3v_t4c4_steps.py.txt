"""Р4-T4C4: ступени E3–E6 на синтетике — известный ответ, PIT («закрыто + 1», будущее не меняет прошлое), мутанты.

Мутации: обучение по парам «закрыто + 1» (E3, E3s, E4, E5, E6); медиана вместо среднего отношения (E3); вес без ограничения [0, 1] (E4/E5); сжатие бумаг снято (E6).
"""
import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t4c4_helpers import T0, T1, aux_of, caught, closed_plus_one, mutant, perturbed, real, steps_of, synth

SP = real("steps")
STAGES = {
    "E3": lambda m, fr, st, aux: m.level_walk(fr, st, fr["lh"].to_numpy(float))[0],
    "E3s": lambda m, fr, st, aux: m.level_walk(fr, st, fr["lh"].to_numpy(float), placebo=True)[0],
    "E4": lambda m, fr, st, aux: m.mix_walk(fr, st, fr["lh"].to_numpy(float), aux["lr"])[0],
    "E5": lambda m, fr, st, aux: m.mix_walk(fr, st, fr["lh"].to_numpy(float), aux["ls"])[0],
    "E6": lambda m, fr, st, aux: m.ticker_walk(fr, st, fr["lh"].to_numpy(float))[0],
    "E6p": lambda m, fr, st, aux: m.ticker_walk(fr, st, fr["lh"].to_numpy(float), shifted=True)[0],
}


@pytest.fixture(scope="module")
def ctx():
    fr = synth(0)
    f2, aux2 = perturbed(fr)
    return fr, aux_of(fr), f2, aux2, steps_of(fr)


@pytest.mark.parametrize("name", sorted(STAGES))
def test_pit_honest(name, ctx):
    fr, aux, f2, aux2, st = ctx
    rows = (fr["date"] < T1).to_numpy()
    assert np.array_equal(STAGES[name](SP, fr, st, aux)[rows], STAGES[name](SP, f2, st, aux2)[rows]), f"{name}: будущее меняет прогноз прошлого"


@pytest.mark.parametrize("name", sorted(set(STAGES) - {"E3s"}))  # E3s: блок случайный (seed = число строк), «закрыто + 1» ловит проверка block_rows ⊆ train ниже
def test_pit_closed_plus_one_caught(name, ctx):
    fr, aux, f2, aux2, st = ctx
    rows = (fr["date"] < T1).to_numpy()

    def check():
        a = STAGES[name](SP, fr, closed_plus_one(fr, st), aux)
        b = STAGES[name](SP, f2, closed_plus_one(f2, st), aux2)
        assert np.array_equal(a[rows], b[rows])
    assert caught(check), f"{name}: «закрыто + 1» не поймано"


def _last_month_train(fr, st):
    s = st[-1]
    return s, s.train


def test_level_known_answer_is_mean_ratio_not_median(ctx):
    """y/F⁰ = const → c = ln const; для тяжёлого хвоста c = ln mean(y/F⁰) строго выше ln median (смещение Йенсена, C3 A4); мутант «медиана» ловится."""
    fr, _, _, _, st = ctx
    lf0 = fr["lh"].to_numpy(float)
    out, log = SP.level_walk(fr.assign(y=np.exp(lf0 + 0.37)), st, lf0)
    assert np.isclose(log[-1]["c"], 0.37) and log[0]["c"] == 0.0 and np.array_equal(out[:50], lf0[:50]), "до 252 закрытых сессий поправки нет"
    rng = np.random.default_rng(5)
    y = np.exp(lf0 + rng.normal(0, 1.0, len(fr)))
    f3 = fr.assign(y=y)
    _, lg = SP.level_walk(f3, st, lf0)
    s, tr = _last_month_train(f3, st)
    assert np.isclose(lg[-1]["c"], np.log(np.mean(y[tr] / np.exp(lf0[tr]))))
    assert lg[-1]["c"] > np.median(np.log(y[tr]) - lf0[tr]) + 0.3
    m = mutant("steps", ("c = F.level_l1(y[rows], lf[rows])", "c = float(np.median(np.log(y[rows]) - lf[rows]))"), tag="median_level")
    assert not np.isclose(m.level_walk(f3, st, lf0)[1][-1]["c"], np.log(np.mean(y[tr] / np.exp(lf0[tr]))), atol=0.05), "мутант «медиана» не отличим"


def test_level_placebo_uses_one_closed_block(ctx):
    fr, _, _, _, st = ctx
    lf0 = fr["lh"].to_numpy(float)
    tr = np.flatnonzero((fr["tp"] <= pd.Timestamp("2019-12-31")).to_numpy())
    rows = SP.block_rows(fr, tr)
    assert 0 < len(np.unique(fr["date"].to_numpy()[rows])) <= SP.BLOCK and set(rows) <= set(tr)
    a, b = SP.level_walk(fr, st, lf0)[1], SP.level_walk(fr, st, lf0, placebo=True)[1]
    assert a[-1]["c"] != b[-1]["c"]


def test_mix_known_answer_weight_and_base_before_min_pool(ctx):
    """y = exp(0.7·ln F⁰ + 0.3·z) → w ≈ 0,3; до 126 закрытых сессий w = 0 (база); строки без z — база; w ∈ [0, 1]."""
    fr, aux, _, _, st = ctx
    lf0 = fr["lh"].to_numpy(float)
    z = lf0 + 0.8 * np.random.default_rng(1).normal(size=len(fr))
    y = np.exp(0.7 * lf0 + 0.3 * z)
    out, log = SP.mix_walk(fr.assign(y=y), st, lf0, z)
    assert abs(log[-1]["w"] - 0.3) < 1e-4 and log[0]["w"] == 0.0 and np.array_equal(out[:50], lf0[:50])
    z2 = z.copy()
    z2[::3] = np.nan
    out2, log2 = SP.mix_walk(fr.assign(y=y), st, lf0, z2)
    assert np.array_equal(out2[::3], lf0[::3]) and all(0.0 <= r["w"] <= 1.0 for r in log2)
    m = mutant("steps", ("return lf[te], {\"w\": 0.0}\n        w = F.fit_pi", "return 0.5 * (lf[te] + z[te]), {\"w\": 0.5}\n        w = F.fit_pi"), tag="half_before_min")
    assert not np.array_equal(m.mix_walk(fr.assign(y=y), st, lf0, z)[0][:50], lf0[:50]), "мутант «½ до минимума» не отличим"


def test_ticker_known_answer_shrinkage_and_placebo_is_neighbour(ctx):
    fr, _, _, _, st = ctx
    lf0 = fr["lh"].to_numpy(float)
    off = fr["ticker"].map({"AAA": 0.4, "BBB": 0.0, "CCC": -0.4}).to_numpy(float)
    f3 = fr.assign(y=np.exp(lf0 + off))
    out, _ = SP.ticker_walk(f3, st, lf0)
    last = (f3["date"] >= pd.Timestamp("2021-06-01")).to_numpy()
    dev = (out - lf0)[last]
    tick = f3["ticker"].to_numpy()[last]
    d = {t: float(np.mean(dev[tick == t])) for t in ("AAA", "BBB", "CCC")}
    assert d["AAA"] > 0.2 > -0.2 > d["CCC"] and abs(d["BBB"]) < 0.1 and d["AAA"] < 0.4, "отклонения бумаг: знак и сжатие к пулу"
    pl, _ = SP.ticker_walk(f3, st, lf0, shifted=True)
    dp = {t: float(np.mean((pl - lf0)[last][tick == t])) for t in ("AAA", "BBB", "CCC")}
    assert np.isclose(dp["AAA"], d["BBB"], atol=1e-9) and np.isclose(dp["BBB"], d["CCC"], atol=1e-9) and np.isclose(dp["CCC"], d["AAA"], atol=1e-9), "плацебо — смещение соседней бумаги"
    m = mutant("steps", ("(len(r) * F.level_l1(y[r], lf[r]) + K_TICK * c0) / (len(r) + K_TICK) - c0", "F.level_l1(y[r], lf[r]) - c0"), tag="no_shrink")
    o2 = m.ticker_walk(f3, st, lf0)[0]
    assert not np.allclose((o2 - lf0)[last], dev, atol=1e-4), "мутант «без сжатия» не отличим"
