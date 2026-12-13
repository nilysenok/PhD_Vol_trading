"""Р4-T4C3, часть 1: D1 гибрида h1 на шкале О — известный ответ, строки без состояния (F = B0, ↺ (48)), PIT, мутанты, регистрация 4 пар.

Мутации: «закрыто + 1» в обучении D1; строки без состояния входят в обучение с z = 0 (цикл 2) или получают поправку; шкала С вместо О — тест `test_gl3v_t4c3_scale.py`.
"""
import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t4c3_helpers import T0, T1, caught, closed_plus_one, mutant, real, steps_of, synth

H1, REG = real("h1"), real("h1reg")


@pytest.fixture(scope="module")
def ctx():
    fr = synth(0)
    rng = np.random.default_rng(4)
    lt = np.log(fr["y"].to_numpy())
    fr["xD"] = 0.5 * (lt - fr["lh"].to_numpy()) + rng.normal(size=len(fr))
    fr.loc[rng.random(len(fr)) < 0.1, "xD"] = np.nan
    f2 = fr.copy()
    fut = (fr["date"] >= T1).to_numpy()
    f2.loc[fut, "xD"] = rng.normal(size=int(fut.sum()))
    f2.loc[(fr["tp"] >= T0).to_numpy(), "y"] = rng.uniform(1e-5, 1e-3, int((fr["tp"] >= T0).sum()))
    return fr, f2, steps_of(fr)


def test_known_answer_slope_and_no_state_rows_equal_base():
    fr = synth(1)
    rng = np.random.default_rng(8)
    z = rng.normal(size=len(fr))
    lf0 = fr["lh"].to_numpy(float)
    fr = fr.assign(y=np.exp(lf0 + 0.8 * z), xD=z)
    fr.loc[rng.random(len(fr)) < 0.1, "xD"] = np.nan
    st = steps_of(fr)
    out = H1.d1_walk(fr, st, lf0, fr["xD"].to_numpy(float))
    bad = fr["xD"].isna().to_numpy()
    assert np.array_equal(out[bad], lf0[bad]), "строка без состояния: F = B0 (↺ (48))"
    late = (fr["date"] >= pd.Timestamp("2020-01-01")).to_numpy() & ~bad
    slope = np.polyfit(z[late], (out - lf0)[late], 1)[0]
    assert 0.65 < slope < 0.9, f"наклон поправки {slope}"
    assert np.allclose(out[(fr["date"] < pd.Timestamp("2017-12-31")).to_numpy()], lf0[(fr["date"] < pd.Timestamp("2017-12-31")).to_numpy()]), "до 252 закрытых сессий — база"


def test_no_state_rows_do_not_enter_training(ctx):
    fr, _, st = ctx
    base = fr["lh"].to_numpy(float)
    x = fr["xD"].to_numpy(float)
    a = H1.d1_walk(fr, st, base, x)
    x2 = np.where(np.isnan(x), 0.0, x)
    b = H1.d1_walk(fr, st, base, x2)
    assert not np.array_equal(a, b), "контроль: подстановка z = 0 меняет результат"
    m = mutant("h1", ("trm = tr[ok[tr]]", "trm = tr"), tag="nan_in_training")
    c = m.d1_walk(fr, st, base, x)
    assert not np.array_equal(a, c), "мутант «строки без состояния в обучении» не отличим"


def _pit(mod, steps_fn, ctx_):
    fr, f2, st = ctx_
    rows = (fr["date"] < T1).to_numpy()
    base = fr["lh"].to_numpy(float)
    a = mod.d1_walk(fr, steps_fn(fr, st), base, fr["xD"].to_numpy(float))
    b = mod.d1_walk(f2, steps_fn(f2, st), base, f2["xD"].to_numpy(float))
    assert np.array_equal(a[rows], b[rows]), "будущее меняет прогноз прошлого"


def test_pit_honest_and_closed_plus_one_caught(ctx):
    _pit(H1, lambda f, s: s, ctx)
    assert caught(_pit, H1, closed_plus_one, ctx), "«закрыто + 1» в D1 не поймано"


def test_pit_check_on_real_function_is_bitwise_on_synthetic(ctx):
    fr, _, _ = ctx
    base = fr["lh"].to_numpy(float)
    ser = {"B0": base, "F": H1.d1_walk(fr, steps_of(fr), base, fr["xD"].to_numpy(float))}
    r = H1.pit_check(fr.assign(tp=fr["tp"]), None, ser, "L")
    assert r["max_abs"] == 0.0 and r["n_cut"] > 0


def test_registration_four_pairs_do_not_clash_with_cycle_2():
    assert len(REG.IDS) == 4 and len(set(REG.IDS)) == 4 and all(i.startswith("T4C3H1.") and i.endswith(".full") for i in REG.IDS)
    assert not any(i.startswith("T4C2H1.") for i in REG.IDS)
