"""Р3-M7T: LSTM / GRU листа Р3-NN (`m7z.nn3_fit`, `nn3_known`, `nn3_k2`) — PIT прогноза шага, вложение ширины 64 в основной код, известные ответы.

Синтетика: 21 признак M7, цель = функция признаков + шум, 2 эпохи, одно зерно (быстро; PIT от числа эпох не зависит).
Мутанты — копии `nn3_fit.py`: стандартизация признаков по всей выборке, среднее и σ цели по всей выборке, другая скорость обучения.
"""
from __future__ import annotations

import models_v2.s14  # noqa: F401  № 152: torch на 1 поток до любых вычислений torch (lightgbm/xgboost в том же процессе)

import numpy as np
import pandas as pd
import pytest

import gl3v_m7t_helpers as H
from models_v2.gl3v.m7 import nn as MAIN
from models_v2.gl3v.m7 import spec
from models_v2.gl3v.m7z import nn3_fit as NF
from models_v2.gl3v.m7z import nn3_k2, nn3_known

Y, D0 = 2019, pd.Timestamp("2019-06-14")


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(spec, "EPOCHS", 2)
    monkeypatch.setattr(spec, "SEEDS", (42,))


def _g(seed=5):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2015-01-01", "2019-12-31")
    X = rng.normal(size=(len(d), len(spec.FC)))
    g = pd.DataFrame(X, columns=spec.FC)
    g["date"], g["ticker"] = d, "T"
    g["y1"] = np.exp(0.4 * X[:, 0] + rng.normal(0, 0.2, len(d)) - 1.0)
    g["tp1"] = list(d[1:]) + [pd.Timestamp("2020-01-02")]
    return g


def _corrupt(g):
    """Бары после D0: признаки ×5 и цель ×3 (и в обучении этого нет: обучение ≤ конец Y−2, валидация ≤ конец Y−1)."""
    late = (g["date"] > D0).to_numpy()
    c = g.copy()
    c.loc[late, spec.FC] = c.loc[late, spec.FC].to_numpy() * 5.0
    c.loc[late, "y1"] = c.loc[late, "y1"].to_numpy() * 3.0
    return c


def _pit_case(mod):
    g = _g()
    a = mod.run_step(g, 1, Y, "gru")
    b = mod.run_step(_corrupt(g), 1, Y, "gru")
    ka, kb = a[a["date"] <= D0], b[b["date"] <= D0]
    assert len(ka) > 100 and len(ka) == len(kb)
    assert np.array_equal(ka["yh42"].to_numpy(), kb["yh42"].to_numpy()), "прогноз даты ≤ d0 зависит от данных после d0"
    assert not np.array_equal(a.loc[a["date"] > D0, "yh42"].to_numpy(), b.loc[b["date"] > D0, "yh42"].to_numpy()), "порча после d0 меняет сами поздние прогнозы"


def test_run_step_pit_future_does_not_change_past_forecast():
    _pit_case(NF)


@pytest.mark.parametrize("old,new", [
    ("mu, sd = F[: tr.max() + 1].mean(0), F[: tr.max() + 1].std(0) + 1e-8", "mu, sd = F.mean(0), F.std(0) + 1e-8"),
    ("ym, ys = ly[tr].mean(), ly[tr].std()", "ym, ys = np.nanmean(ly), np.nanstd(ly)"),
])
def test_run_step_pit_mutants_caught(old, new):
    with pytest.raises(AssertionError):
        _pit_case(H.mutant("nn3_fit", old, new))


def test_run_step_training_window_is_closed_pairs_only():
    g = _g()
    tr, va, te = MAIN.split(g, 1, Y)
    tp = pd.to_datetime(g["tp1"]).to_numpy()
    assert (tp[tr] <= np.datetime64(f"{Y - 2}-12-31")).all() and (tp[va] <= np.datetime64(f"{Y - 1}-12-31")).all()
    assert set(g["date"].dt.year.to_numpy()[va]) == {Y - 1} and set(g["date"].dt.year.to_numpy()[te]) == {Y}


# ---------- ширина: 64 = основной код побитно, 32 — иной ----------
def _width_case(mod):
    g = _g()
    main = MAIN.run_step(g, 1, Y, "lstm")
    w64 = mod.run_step(g, 1, Y, "lstm", hidden=64)
    assert np.array_equal(main["yh42"].to_numpy(), w64["yh42"].to_numpy()), "hidden = 64 побитно равен основному"
    w32 = mod.run_step(g, 1, Y, "lstm")
    assert not np.array_equal(main["yh42"].to_numpy(), w32["yh42"].to_numpy())
    assert mod.HIDDEN == 32


def test_width_64_equals_main_bitwise_and_default_is_32():
    _width_case(NF)


@pytest.mark.parametrize("old,new", [("opt = torch.optim.Adam(net.parameters(), lr=1e-3)", "opt = torch.optim.Adam(net.parameters(), lr=1e-2)"),
                                     ("HIDDEN = 32", "HIDDEN = 64"),
                                     ("torch.manual_seed(seed)", "torch.manual_seed(seed + 1)")])
def test_width_mutants_caught(old, new):
    with pytest.raises(AssertionError):
        _width_case(H.mutant("nn3_fit", old, new))


# ---------- известные ответы и к2 ----------
def test_check_known_nn3_rc0():
    assert nn3_known.check_known() == 0


def test_nn3_k2_paths_and_ids():
    assert nn3_k2.path_of("LSTM", "dev", 1).name == "M7-LSTM-dev_h1.parquet"
    assert nn3_k2.path_of("LSTMS", "full", 22).name == "M7-NN3-LSTM-full_h22.parquet"
    assert set(nn3_k2.SERIES) == {"LSTM", "GRU", "LSTMS", "GRUS"}
    assert len({i for d in nn3_k2.IDS.values() for i in d.values()}) == 8
    mut = H.mutant("nn3_k2", 'f"M7-NN3-{m[:-1]}"', 'f"M7-{m[:-1]}"')               # простая версия читает ряд основной
    assert mut.path_of("LSTMS", "full", 22).name != "M7-NN3-LSTM-full_h22.parquet"
