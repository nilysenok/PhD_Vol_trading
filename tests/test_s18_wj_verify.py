"""W2-J, независимая проверка (стадия 2): известный ответ, PIT на реальном пути, мутации (подмены через monkeypatch, без остатков).
Реальная цель t⁺ в потерях не используется; синтетика RV* = F^fr(k*)·Z над реальным путём. Сверка выходов с parquet — без импорта оценщика."""
import torch  # noqa: F401  (первым: класс № 152)

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import wj_walk as WJ

CUT = pd.Timestamp("2024-06-03")


@pytest.fixture(scope="module")
def env():
    dat = WJ.load()
    cs = WJ.grid_c(dat)
    lnfs = {k: WJ.lnffr(dat, c) for k, c in cs.items()}
    return dat, cs, lnfs


def synth(dat, lnfs, k, sigma, seed=7):
    z = np.random.default_rng(seed).standard_normal(len(dat.c8))
    return np.exp(lnfs[k]) * np.exp(sigma * z - 0.5 * sigma ** 2)


def decs(dat, lnfs, rv, gate=True):
    x0 = WJ.x0_of(dat, rv)
    return [WJ.decide(dat, i, lnfs, rv, x0, gate) for i in range(len(dat.months))]


def el(ds):
    return [r for r in ds if r["elig"]]


def test_grid_is_reachable_and_nested(env):
    dat, cs, _ = env
    assert len(WJ.GRID) == 25 and WJ.ONE in WJ.GRID
    assert np.array_equal(WJ.path(dat, WJ.ONE), dat.th)
    assert not np.array_equal(WJ.path(dat, (0.5, 0.5)), dat.th)
    assert len({cs[k].tobytes() for k in WJ.GRID}) == 25


SEEDS = (20261116, 1, 2, 3, 7, 11, 12, 13)   # один сид нерепрезентативен: доля ложного допуска 0,12…0,82 по сидам


def rate(dat, lnfs, ks, sigma, f, gate=True):
    return float(np.mean([np.mean([f(r) for r in el(decs(dat, lnfs, synth(dat, lnfs, ks, sigma, s), gate))]) for s in SEEDS]))


def test_known_answer_gate_passes_and_k_star_recovered_on_average(env):
    dat, _, lnfs = env
    assert rate(dat, lnfs, (0.0, 0.5), 0.01, lambda r: r["adm"]) >= 0.9
    assert rate(dat, lnfs, (0.0, 0.5), 0.01, lambda r: r["k"] == (0.0, 0.5)) >= 0.75


def test_null_world_false_update_rate_bounded_on_average(env):
    dat, _, lnfs = env
    assert rate(dat, lnfs, WJ.ONE, 0.5, lambda r: r["k"] != WJ.ONE) <= 0.5


def test_mutation_no_gate_moves_more_in_null_world(env):
    dat, _, lnfs = env
    honest = rate(dat, lnfs, WJ.ONE, 0.5, lambda r: r["k"] != WJ.ONE)
    assert rate(dat, lnfs, WJ.ONE, 0.5, lambda r: r["k"] != WJ.ONE, gate=False) > honest + 0.3


def test_mutation_grid_without_partial_steps_is_caught(env, monkeypatch):
    dat, _, lnfs = env
    monkeypatch.setattr(WJ, "GRID", [WJ.ONE])
    h = el(decs(dat, lnfs, synth(dat, lnfs, (0.0, 0.5), 0.01)))
    assert np.mean([r["k"] == (0.0, 0.5) for r in h]) < 0.9


def test_mutation_validation_inside_training_inflates_gate(env, monkeypatch):
    dat, _, lnfs = env
    def meanG(): return rate(dat, lnfs, WJ.ONE, 0.5, lambda r: float(np.mean(r["G"])))
    honest = meanG()
    real_blocks = W.blocks
    monkeypatch.setattr(W, "blocks", lambda Q, nb=W.NB: [(np.concatenate([T, V]), V) for T, V in real_blocks(Q, nb)])
    assert meanG() < honest - 1e-4       # блок валидации в обучении занижает G (оптимизм)


def test_pit_future_corruption_does_not_change_past_decisions(env):
    dat, _, lnfs = env
    rv = synth(dat, lnfs, WJ.ONE, 0.5)
    rv2 = rv.copy()
    rv2[pd.DatetimeIndex(dat.ctx.x["t_plus"]) > CUT] *= 7.0
    i_cut = [i for i, (a, _) in enumerate(dat.months) if dat.d[a] == CUT][0]
    h1, h2 = decs(dat, lnfs, rv), decs(dat, lnfs, rv2)
    for i in range(i_cut + 1):
        assert h1[i]["k"] == h2[i]["k"] and np.array_equal(h1[i]["G"], h2[i]["G"], equal_nan=True)


def test_mutation_closed_plus_one_is_caught(env, monkeypatch):
    dat, _, lnfs = env
    rv = synth(dat, lnfs, WJ.ONE, 0.5)
    rv2 = rv.copy()
    rv2[pd.DatetimeIndex(dat.ctx.x["t_plus"]) > CUT] *= 7.0
    i_cut = [i for i, (a, _) in enumerate(dat.months) if dat.d[a] == CUT][0]

    class Plus1:
        def __getattr__(self, n):
            return getattr(RL, n)

        @staticmethod
        def pool_of(arch, D, x, a):
            P = RL.pool_of(arch, D, x, a)
            return np.append(P, P.max() + 1) if len(P) and P.max() + 1 < len(x) else P

    monkeypatch.setattr(WJ, "RL", Plus1())
    assert not np.array_equal(decs(dat, lnfs, rv)[i_cut]["G"], decs(dat, lnfs, rv2)[i_cut]["G"])


def test_mutation_future_rv_in_gate_target_is_caught(env):
    """цель блока V_b сдвинута на +1 строку (прогноз видит завтрашнюю RV): допуск при k* = (1, 1) растёт."""
    dat, _, lnfs = env
    rv = synth(dat, lnfs, WJ.ONE, 0.5)
    honest = np.mean([r["adm"] for r in el(decs(dat, lnfs, rv))])
    rv_leak = np.roll(rv, -1)           # ряд с утечкой: цель дня j = цель j+1
    mut = np.mean([r["adm"] for r in el(decs(dat, lnfs, rv_leak))])
    assert mut != honest


def test_published_series_vs_parquet_bitwise_and_degenerate_claim():
    R = "data/regen/harj_struct/"
    rck, j1, j1c = pd.read_parquet(R + "R/rck.parquet"), pd.read_parquet(R + "W2/J/W2-J1.parquet"), pd.read_parquet(R + "W2/J/W2-J1c.parquet")
    assert np.array_equal(j1["F"].to_numpy(), rck["F"].to_numpy())
    assert not ((j1["k_L"] != 1) | (j1["k_S"] != 1)).any()
    assert int(j1.loc[j1["adm"], "d"].dt.to_period("M").nunique()) == 6
    m = j1c[j1c["elig"]].groupby(j1c["d"].dt.to_period("M"))[["k_L", "k_S"]].first()
    assert int(((m["k_L"] != 1) | (m["k_S"] != 1)).sum()) == 23 and len(m) == 50
