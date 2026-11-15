"""Проверка W1-C (бэггинг процедуры R): известные ответы под риски RISKS.md и мутации на копиях `wc_walk.py`.
Мутант загружается из текста по уникальному имени и не попадает в sys.modules (класс № 43/52/110); файлы выходов не пишутся."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as W  # noqa: E402
from models_v2.s18 import wc_walk as WC  # noqa: E402

SRC = Path(WC.__file__)


def mutant(tmp_path, old: str, new: str, name: str):
    txt = SRC.read_text(encoding="utf-8")
    assert txt.count(old) == 1, old
    p = tmp_path / (name + ".py")
    p.write_text(txt.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("wc_mut_" + name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def real():
    ctx, rk = W.make_ctx("CK"), pd.read_parquet(WC.RCK)
    xd = pd.DatetimeIndex(ctx.x["d"])
    act = [(a, b) for a, b in W.month_bounds(ctx) if xd[a] >= pd.Timestamp("2022-03-01") and b < len(xd)]
    return ctx, rk, act[0]


# ---- веса ----
def test_weights_known_properties():
    ws = [WC.weights(b) for b in range(1, 6)]
    assert len({w.tobytes() for w in ws}) == 5
    assert np.array_equal(WC.weights(0), np.ones(2198, int))
    for w in ws:
        assert (w.reshape(-1)[:2100].reshape(-1, 21) == w[:2100:21, None]).all()


def test_mut_weights_seed_without_b(tmp_path):
    m = mutant(tmp_path, "default_rng((SEED, b))", "default_rng((SEED, 1))", "w1")
    assert len({m.weights(b).tobytes() for b in range(1, 6)}) == 1  # мутант вырожден; честный код — 5 разных
    assert len({WC.weights(b).tobytes() for b in range(1, 6)}) == 5


# ---- агрегатор ----
def test_bag_known_answer_and_arithmetic_mutant(tmp_path):
    c0 = np.linspace(0.5, 2, 10)
    d = 0.3
    C, _ = WC.bag_c([c0 * math.exp(d), c0 * math.exp(-d)], c0)
    assert np.allclose(C, c0, rtol=1e-15)
    m = mutant(tmp_path, "dev = np.mean([np.log(C) - np.log(c0) for C in Cs], axis=0)",
               "dev = np.log(np.mean([C / c0 for C in Cs], axis=0))", "arith")
    Cm, _ = m.bag_c([c0 * math.exp(d), c0 * math.exp(-d)], c0)
    assert not np.allclose(Cm, c0, rtol=1e-6)


def test_expand_known_and_mutant(tmp_path):
    w = np.array([0, 2, 1, 3, 0])
    assert WC.expand(np.array([1, 2, 3, 4]), w).tolist() == [1, 1, 2, 3, 3, 3]
    m = mutant(tmp_path, "np.repeat(S, np.asarray(w)[S])", "np.repeat(S, np.asarray(w)[:len(S)])", "exp")
    assert m.expand(np.array([1, 2, 3, 4]), w).tolist() != [1, 1, 2, 3, 3, 3]


# ---- реальный путь ----
def _pool(real):
    ctx, rk, (a, b) = real
    return ctx, rk, a, b, RL.pool_of("CK", ctx.D, ctx.x, a)


def _rand_w(seed=5):
    return np.random.default_rng(seed).poisson(1.0, 2198)


def _G(mod, ctx, P, w):
    return mod.choose_member(ctx, P, w)[2]


def test_member_w1_equals_srck_month(real):
    ctx, rk, a, b, P = _pool(real)
    ref = W.fit_month(ctx, P, ctx.dp[a:b], ctx.x["C"].to_numpy(float)[a:b], "R")
    got = WC.fit_member(ctx, P, ctx.dp[a:b], ctx.x["C"].to_numpy(float)[a:b], np.ones(2198, int))
    for k in ("lam", "c", "m", "theta", "C", "G"):
        assert np.array_equal(np.asarray(ref[k]), np.asarray(got[k]), equal_nan=True), k


def test_validation_not_weighted_and_not_in_training(real, tmp_path):
    ctx, rk, a, b, P = _pool(real)
    w = _rand_w()
    w2 = w.copy()
    for _, V in W.blocks(P):
        w2[V] = 7   # вес только на позициях блоков валидации
    G0, G1 = _G(WC, ctx, P, w), _G(WC, ctx, P, w2)
    assert G0[0.1][0] == G1[0.1][0]   # T_0 раньше всех V: вес на V его не меняет
    only_last = w.copy()
    only_last[W.blocks(P)[-1][1]] = 9
    assert _G(WC, ctx, P, only_last)[0.1][-1] == G0[0.1][-1]  # вес на V_последнего не меняет его G
    m = mutant(tmp_path, "Te = expand(T, w)", "Te = expand(np.concatenate([T, Vb]), w)", "vin")
    assert _G(m, ctx, P, only_last)[0.1][-1] != G0[0.1][-1]   # мутант: V в обучении ловится
    mv = mutant(tmp_path, "float(RL.ell(ctx.rv[Vb], lnf).mean())", "float(np.average(RL.ell(ctx.rv[Vb], lnf), weights=w[Vb] + 1e-9))", "vw")
    assert _G(mv, ctx, P, w) != _G(WC, ctx, P, w)   # мутант: валидация взвешена


def test_weights_matter_and_mutant_ignoring_them(real, tmp_path):
    ctx, rk, a, b, P = _pool(real)
    w = _rand_w()
    assert _G(WC, ctx, P, w) != _G(WC, ctx, P, np.ones(2198, int))
    m = mutant(tmp_path, "Te = expand(T, w)", "Te = np.asarray(T)", "nw")
    assert _G(m, ctx, P, w) == _G(m, ctx, P, np.ones(2198, int))  # мутант веса игнорирует, честный — нет


def test_n_eff_is_sum_of_weights_and_mutant(real, tmp_path):
    ctx, rk, a, b, P = _pool(real)
    w = _rand_w()
    c0 = ctx.x["C"].to_numpy(float)[a:b]
    assert WC.fit_member(ctx, P, ctx.dp[a:b], c0, w)["n_eff"] == int(w[P].sum())
    m = mutant(tmp_path, "Pe = expand(P, w)", "Pe = np.asarray(P)", "pe")
    assert m.fit_member(ctx, P, ctx.dp[a:b], c0, w)["n_eff"] != int(w[P].sum())


def test_s_d_sign_and_known_formula(real):
    ctx, rk, (a, b) = real
    r = WC.month(ctx, a, b, rk, members=(1, 2, 3))
    VP = ctx.view(RL.pool_of("CK", ctx.D, ctx.x, a))
    dev = np.mean([WC._dev_pool(m["theta"], m["lam"], VP) for m in r["res"]], axis=0)
    dr = WC._dev_pool(rk[WC.NAMES].to_numpy(float)[a], float(rk["lam"].iloc[a]), VP)
    assert r["s"] == pytest.approx(float(np.mean(dev - dr)), abs=1e-15)
    if r["s"] != 0.0:
        assert np.sign(r["s"]) == np.sign(np.mean(dev - dr))


def test_s_d_sign_mutant_caught(real, tmp_path):
    ctx, rk, (a, b) = real
    m = mutant(tmp_path, "s = float(np.mean(np.mean([", "s = -float(np.mean(np.mean([", "sgn")
    r0, r1 = WC.month(ctx, a, b, rk, members=(1, 2, 3)), m.month(ctx, a, b, rk, members=(1, 2, 3))
    assert r0["s"] != 0.0 and r1["s"] == -r0["s"]
    VP = ctx.view(RL.pool_of("CK", ctx.D, ctx.x, a))
    dev = np.mean([WC._dev_pool(q["theta"], q["lam"], VP) for q in r0["res"]], axis=0)
    dr = WC._dev_pool(rk[WC.NAMES].to_numpy(float)[a], float(rk["lam"].iloc[a]), VP)
    assert float(np.mean(dev - dr)) == pytest.approx(r0["s"], abs=1e-15)
    assert float(np.mean(dev - dr)) != pytest.approx(r1["s"], abs=1e-15)   # мутант с обратным знаком расходится


def test_ck_theta_single_so_s_d_exact(real):
    ctx, rk, a, b, P = _pool(real)
    w = _rand_w()
    c0 = ctx.x["C"].to_numpy(float)[a:b]
    r = WC.fit_member(ctx, P, ctx.dp[a:b], c0, w)
    if True:
        assert r["lam"] > 0, "для проверки нужен активный член; подберите w/месяц"
        Pe = WC.expand(P, w)
        th = RL.fit_r(ctx.view_train(Pe), "CK", r["lam"], r["c"], r["m"], "R", corr=ctx.corr(Pe))
        assert len(th) == 1     # C-K: один θ, среднее по перезапускам не нужно
        lnc = RL.lnc_of(torch.as_tensor(np.asarray(r["theta"], float)), ctx.view(ctx.dp[a:b]), "CK").numpy()
        assert np.allclose(lnc, np.log(r["C"]), rtol=0, atol=1e-12)


def test_pit_real_path_and_closed_plus_one_mutant(real, tmp_path):
    from models_v2.s18 import r_walk_chk as RC
    ctx, rk, (a, b) = real
    xd = pd.DatetimeIndex(ctx.x["d"])
    _, cb = RC._spoiled("CK", ctx, xd[a], xd[b - 1], 3)
    keys = ("lam", "w", "G", "c", "m", "theta", "C")
    r0 = WC.month(ctx, a, b, rk, members=(1, 2))
    r1 = WC.month(cb, a, b, rk, members=(1, 2))
    assert all(RC._same(u, v, keys) for u, v in zip(r0["res"], r1["res"])) and r0["s"] == r1["s"]
    m = mutant(tmp_path, 'RL.pool_of("CK", ctx.D, ctx.x, a)', 'RL.pool_of("CK", ctx.D, ctx.x, a + 3)', "pit")
    q0, q1 = m.month(ctx, a, b, rk, members=(1, 2)), m.month(cb, a, b, rk, members=(1, 2))
    assert not all(RC._same(u, v, keys) for u, v in zip(q0["res"], q1["res"]))
