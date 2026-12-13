"""T2S6: вложение (база листа = записанный ряд `T2S4.Kc` побитно), гиперпараметры доходят до модели, у Ds результат не зависит от зерна."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from gl3v_t2s6_helpers import cfg, synth

from models_v2.gl3v.t2 import steps
from models_v2.gl3v.t2s6 import calc, spec as S


def test_base_equals_recorded_kc_series_bitwise_2017_2019():
    cx = calc.make_ctx(22)
    got = calc.series(cx, S.BASE_CFG, 42, (2017, 2018, 2019))[0].sort_values(["date", "ticker"], ignore_index=True)
    ref = pd.read_parquet(S.KC_FILE)
    ref = ref[ref["date"].dt.year.isin((2017, 2018, 2019))].sort_values(["date", "ticker"], ignore_index=True)
    assert len(got) == len(ref) and np.array_equal(got["F"].to_numpy(), ref["F"].to_numpy()) and np.array_equal(got["trees"].to_numpy(), ref["trees"].to_numpy())


def test_base_hp_equal_dissertation_hp_with_depth_3():
    hp = calc.hp_of(S.BASE_CFG)
    assert hp == {**steps.hp_json(22), "max_depth": 3, "n_jobs": calc.NJOBS}


@pytest.mark.parametrize("kw, key", [({"mcw": 200.0}, "min_child_weight"), ({"lam": 300.0}, "reg_lambda"), ({"sub": 1.0}, "subsample")])
def test_hyperparameter_reaches_the_model(kw, key):
    """Мутант «гиперпараметр не передан»: объявленное значение попадает и в HP, и в обученную модель (не только в имя)."""
    c = cfg(**kw)
    assert calc.hp_of(c)[key] == list(kw.values())[0]
    cx = synth()
    t, valid = cx.target("abs")
    m, _, _ = calc.fit_anchor(cx, cx.X, t, valid, c, 2021, 42)
    assert float(m.get_params()[key]) == list(kw.values())[0]
    base = calc.fit_anchor(cx, cx.X, t, valid, cfg(), 2021, 42)[0]
    assert float(base.get_params()[key]) != list(kw.values())[0]


def test_hyperparameters_change_the_forecast_and_complexity_does_not_grow():
    cx = synth()
    f0 = calc.series(cx, cfg(), 42, (2021,))[0]["F"].to_numpy()
    for kw in ({"mcw": 800.0}, {"lam": 3000.0}):
        f = calc.series(cx, cfg(**kw), 42, (2021,))[0]["F"].to_numpy()
        assert not np.array_equal(f, f0)
    t, valid = cx.target("abs")
    n0 = calc.fit_anchor(cx, cx.X, t, valid, cfg(), 2021, 42)[2]["leaves"]
    for kw in ({"mcw": 800.0}, {"lam": 3000.0}):
        assert calc.fit_anchor(cx, cx.X, t, valid, cfg(**kw), 2021, 42)[2]["leaves"] <= n0 <= 8 * 51


def test_ds_without_subsample_does_not_depend_on_seed_but_base_does():
    cx = synth()
    f = lambda c, s: calc.series(cx, c, s, (2021,))[0]["F"].to_numpy()  # noqa: E731
    assert np.array_equal(f(cfg(sub=1.0), 42), f(cfg(sub=1.0), 43))
    base = cfg(sub=0.64)  # у HP диссертации подвыборка 0,64 — зёрна различаются
    assert not np.array_equal(f(base, 42), f(base, 43))


def test_leaves_not_more_than_2_pow_depth_per_tree():
    cx = synth()
    t, valid = cx.target("abs")
    _, n, inf = calc.fit_anchor(cx, cx.X, t, valid, cfg(depth=3), 2021, 42)
    assert 0 < inf["leaves"] <= 8 * n and inf["trees"] == n


def test_control_file_describes_base_models_if_present():
    """`run control` пишет файл только при побитном совпадении: пять якорей, 51 дерево на каждом."""
    p = S.OUT / "T2S6.B_control_h22.json"
    if not p.exists():
        pytest.skip("run control ещё не выполнялся")
    md = json.loads(p.read_text())["models"]
    assert len(md) == 5 and all(m["trees"] == 51 and m["leaves"] > 0 for m in md)
