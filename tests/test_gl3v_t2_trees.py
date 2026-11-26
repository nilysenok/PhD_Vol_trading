"""T2-T: ранняя остановка и число деревьев (`es_best`, X3a/X3b), детерминизм (М-17), ключ кэша кривых блоков (Д5, № 38/69).
Известные ответы на заданных кривых; es_best сверяется с ранней остановкой самого XGBoost. Мутанты — копии `steps`."""
from __future__ import annotations

import copy
import functools
import types

import numpy as np
import pytest
import xgboost as xgb

from tests.gl3v_t2_helpers import SMALL_HP, caught, fast_env, make_ctx, mutant, real, synth_panel


@functools.lru_cache(maxsize=None)
def _P():
    return synth_panel(2)


def check_es_best(M, mp=None) -> None:
    f = M.es_best
    assert f([3, 3, 3, 3, 3, 3], 3) == 0, "равенство — не улучшение (строгое <)"
    assert f([3, 2, 2.5, 2.5, 2.5, 1.0], 3) == 1, "остановка при t − best ≥ patience: поздний минимум не виден"
    assert f([3, 2, 2.5, 2.5, 1.0, 0.5], 3) == 5, "улучшение на t − best = patience−1 обязано продлевать"
    assert f([5, 4, 3, 2, 1], 50) == 4


def check_es_vs_xgboost(M, mp=None) -> None:
    """Независимый оракул: best_iteration самой XGBoost при patience p = es_best(кривая без ES, p)."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 4))
    y = X[:, 0] + rng.normal(size=500)
    kw = dict(tree_method="hist", n_jobs=1, verbosity=0, random_state=1, learning_rate=0.4, max_depth=4, subsample=1.0)
    for p in (3, 7):
        full = xgb.XGBRegressor(n_estimators=120, **kw).fit(X[:300], y[:300], eval_set=[(X[300:], y[300:])], verbose=False)
        es = xgb.XGBRegressor(n_estimators=120, early_stopping_rounds=p, **kw).fit(X[:300], y[:300], eval_set=[(X[300:], y[300:])], verbose=False)
        assert es.get_booster().num_boosted_rounds() < 120
        assert M.es_best(full.evals_result()["validation_0"]["rmse"], p) == es.best_iteration, f"es_best ≠ best_iteration XGBoost (p={p})"


def test_es_best_honest():
    check_es_best(real("steps"))
    check_es_vs_xgboost(real("steps"))


ES_MUT = [("ties_improve", ("if curve[t] < bv:", "if curve[t] <= bv:")), ("patience_off_by_one", ("elif t - best >= patience:", "elif t - best > patience:"))]


@pytest.mark.parametrize("tag,repl", ES_MUT, ids=[m[0] for m in ES_MUT])
def test_es_best_mutants_caught(tag, repl):
    assert caught(check_es_best, mutant("steps", repl, tag="es_" + tag)), f"мутант {tag} не пойман"


def _curve(m: int, w: float = 1.0, n: int = 40) -> np.ndarray:
    return w * (np.arange(n) - m) ** 2.0 + 1.0


def _stub(curves: dict):
    return types.SimpleNamespace(blocks=lambda Y: list(curves))


def check_trees_blocks(M, mp) -> None:
    sp = real("spec").Spec
    mp.setattr(M, "curve_block", lambda ctx, s, b, hp, seed: curves[b])
    curves = {2016: _curve(1), 2017: _curve(1), 2018: _curve(7)}  # best_iteration + 1 = 2, 2, 8: медиана 2, среднее 4
    assert M.trees_blocks(_stub(curves), sp(trees="blk_med"), 2019, {}, 42) == 2, "X3a: медиана best_iteration+1 по блокам"
    curves = {2016: _curve(2, 1.0), 2017: _curve(6, 4.0), 2018: _curve(3, 1.0)}  # argmin средней кривой 5 → 6 деревьев
    assert M.trees_blocks(_stub(curves), sp(trees="blk_arg"), 2019, {}, 42) == 6, "X3b: argmin средней по блокам кривой, +1"


def test_trees_blocks_honest(monkeypatch):
    check_trees_blocks(real("steps"), monkeypatch)


TB_MUT = [("x3a_mean_not_median", ("np.median(", "np.mean(")), ("x3b_last_block_only", ("np.mean(cs, axis=0)", "cs[-1]")),
          ("x3b_no_plus_one", ("np.argmin(np.mean(cs, axis=0))) + 1", "np.argmin(np.mean(cs, axis=0)))"))]


@pytest.mark.parametrize("tag,repl", TB_MUT, ids=[m[0] for m in TB_MUT])
def test_trees_blocks_mutants_caught(tag, repl, monkeypatch):
    assert caught(check_trees_blocks, mutant("steps", repl, tag="tb_" + tag), monkeypatch), f"мутант {tag} не пойман"


def check_determinism(M, mp=None) -> None:
    """М-17: nthread = 1, seed передан; повтор побитно; другой seed (subsample < 1) — другой прогноз."""
    m = M.make(SMALL_HP, 42, 10, False)
    assert m.get_params()["n_jobs"] == 1 and m.get_params()["random_state"] == 42
    X = np.random.default_rng(0).normal(size=(400, 4))
    y = X[:, 0] + np.random.default_rng(1).normal(size=400)
    p = [M.make(SMALL_HP, s, 10, False).fit(X, y).predict(X) for s in (42, 42, 43)]
    assert np.array_equal(p[0], p[1]), "повторный запуск не побитный"
    assert not np.array_equal(p[0], p[2]), "seed не влияет на подгонку (не передан)"


def test_determinism_honest():
    check_determinism(real("steps"))
    p = real("core").json_params(5)
    assert p["n_jobs"] == 1 and p["random_state"] == 42


DET_MUT = [("threads_2", ('"n_jobs": 1, "verbosity": 0}', '"n_jobs": 2, "verbosity": 0}')),
           ("seed_not_passed", ('"random_state": int(seed), ', ""))]


@pytest.mark.parametrize("tag,repl", DET_MUT, ids=[m[0] for m in DET_MUT])
def test_determinism_mutants_caught(tag, repl):
    assert caught(check_determinism, mutant("steps", repl, tag="det_" + tag)), f"мутант {tag} не пойман"


def _cache_files(tmp) -> int:
    return len(list((tmp / "cache").glob("curve_*.npy"))) if (tmp / "cache").exists() else 0


def check_cache_key(M, mp, tmp) -> None:
    """Д5: любая смена входа кривой блока (HP, seed, блок, цель, потолок, код, данные) — промах кэша; тот же вход — попадание."""
    fast_env(mp, tmp, M)
    cx = make_ctx(mp, _P(), h=5)
    sp = real("spec").Spec()
    c0 = M.curve_block(cx, sp, 2018, SMALL_HP, 42)
    assert _cache_files(tmp) == 1 and np.array_equal(M.curve_block(cx, sp, 2018, SMALL_HP, 42), c0) and _cache_files(tmp) == 1
    other = copy.copy(cx)
    other.key = cx.key + "x"
    steps_ = [("hp", lambda: M.curve_block(cx, sp, 2018, {**SMALL_HP, "max_depth": 4}, 42)),
              ("seed", lambda: M.curve_block(cx, sp, 2018, SMALL_HP, 43)),
              ("block", lambda: M.curve_block(cx, sp, 2019, SMALL_HP, 42)),
              ("target", lambda: M.curve_block(cx, real("spec").Spec(target="avg"), 2018, SMALL_HP, 42)),
              ("data", lambda: M.curve_block(other, sp, 2018, SMALL_HP, 42)),
              ("cap", lambda: (mp.setattr(M, "CAP", M.CAP + 1), M.curve_block(cx, sp, 2018, SMALL_HP, 42))),
              ("code", lambda: (mp.setattr(M, "code_sha", lambda: "другой код"), M.curve_block(cx, sp, 2018, SMALL_HP, 42)))]
    for k, (name, call) in enumerate(steps_, start=2):
        call()
        assert _cache_files(tmp) == k, f"Д5: подмена входа «{name}» при том же ключе кэша кривой блока (попадание в кэш)"


def test_cache_key_honest(monkeypatch, tmp_path):
    check_cache_key(real("steps"), monkeypatch, tmp_path)


_KEY = "[ctx.key, sp.target, b, hp, seed, CAP, code_sha()]"
KEY_MUT = [("ctx_key", "[sp.target, b, hp, seed, CAP, code_sha()]"), ("target", "[ctx.key, b, hp, seed, CAP, code_sha()]"),
           ("block", "[ctx.key, sp.target, hp, seed, CAP, code_sha()]"), ("hp", "[ctx.key, sp.target, b, seed, CAP, code_sha()]"),
           ("seed", "[ctx.key, sp.target, b, hp, CAP, code_sha()]"), ("cap", "[ctx.key, sp.target, b, hp, seed, code_sha()]"),
           ("code", "[ctx.key, sp.target, b, hp, seed, CAP]")]


@pytest.mark.parametrize("name,new", KEY_MUT, ids=[m[0] for m in KEY_MUT])
def test_cache_key_mutants_caught(name, new, monkeypatch, tmp_path):
    M = mutant("steps", (_KEY, new), tag="key_no_" + name)
    assert caught(check_cache_key, M, monkeypatch, tmp_path), f"мутант «ключ кэша без {name}» не пойман"
