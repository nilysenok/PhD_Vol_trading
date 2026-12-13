"""T2-T: шаг скользящего контроля `t2.steps.step`: очистка по t⁺ у X2a/X2b (№ 15, 100), блок ES вне обучения (№ 99),
`iteration_range` = число деревьев (D-3, М-6). Модели XGBoost маленькие, одним потоком; мутанты — копии `steps` в scratchpad."""
from __future__ import annotations

import functools

import numpy as np
import pytest
import xgboost as xgb

from tests.gl3v_t2_helpers import caught, end_of, fast_env, make_ctx, mutant, real, synth_panel

HP1 = {"max_depth": 3, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1,
       "reg_alpha": 0.0, "reg_lambda": 1.0, "gamma": 0.0}
Y = 2019


@functools.lru_cache(maxsize=None)
def _P():
    return synth_panel(1)


def _spied(M, mp):
    rec = {"es": [], "n": [], "es_n": None}
    f_es, f_n = M.fit_es, M.fit_n

    def es(X, y, tr, va, hp, seed, cap):
        rec["es"].append((np.array(tr), np.array(va)))
        r = f_es(X, y, tr, va, hp, seed, cap)
        rec["es_n"] = r[1]
        return r

    def fn(X, y, tr, hp, seed, n):
        rec["n"].append((np.array(tr), n))
        return f_n(X, y, tr, hp, seed, n)

    mp.setattr(M, "fit_es", es)
    mp.setattr(M, "fit_n", fn)
    return rec


def _run(M, mp, tmp, split):
    fast_env(mp, tmp, M)
    cx = make_ctx(mp, _P(), h=5)
    rec = _spied(M, mp)
    r = M.step(cx, real("spec").Spec(split=split), Y, 42, hp=HP1)
    return cx, rec, r


def check_split(M, mp, tmp, split: str) -> None:
    cx, rec, r = _run(M, mp, tmp, split)
    tr_exp = np.flatnonzero(cx.tp <= end_of(Y - 2))
    va_exp = np.flatnonzero((cx.year == Y - 1) & (cx.tp <= end_of(Y - 1)))
    (tr, va), = rec["es"]
    assert np.array_equal(tr, tr_exp), "X2a: обучение ES-модели не «t⁺ ≤ 31.12.(Y−2)»"
    assert np.array_equal(va, va_exp), "X2a: валидация ES не «год Y−1 с t⁺ ≤ 31.12.(Y−1)»"
    assert not set(tr) & set(va), "блок ES вошёл в обучение (№ 99)"
    assert np.array_equal(r["idx"], np.flatnonzero(cx.year == Y)) and r["n"] == rec["es_n"]
    if split == "p1":
        assert rec["n"] == [], "p1: дообучения быть не должно"
        return
    (allp, n), = rec["n"]
    assert np.array_equal(allp, np.flatnonzero(cx.tp <= end_of(Y - 1))), "X2b: дообучение не на всех парах t⁺ ≤ 31.12.(Y−1) (№ 100)"
    assert n == rec["es_n"] and (cx.tp[allp] < np.datetime64(f"{Y}-01-01")).all() and not (cx.year[allp] == Y).any()


@pytest.mark.parametrize("split", ["p1", "p0"])
def test_split_honest(split, monkeypatch, tmp_path):
    check_split(real("steps"), monkeypatch, tmp_path, split)


_L = 'tr, va = ctx.diss(Y, valid) if sp.split == "diss" else ctx.block(Y - 1, valid)'
_A = 'allp = ctx.full(Y, valid) if sp.split == "p0" else tr'
SPLIT_MUT = [
    ("es_block_in_training", (_L, _L + "\n    tr = np.union1d(tr, va)"), "p1"),
    ("x2a_unpurged_diss_split", (_L, "tr, va = ctx.diss(Y, valid)"), "p1"),
    ("final_without_last_pairs", (_A, 'allp = ctx.full(Y, valid)[:-30] if sp.split == "p0" else tr'), "p0"),
    ("final_is_es_model_only", (_A, "allp = tr"), "p0"),
    ("final_with_year_Y", (_A, 'allp = np.flatnonzero((ctx.year <= Y) & valid) if sp.split == "p0" else tr'), "p0"),
]


@pytest.mark.parametrize("tag,repl,split", SPLIT_MUT, ids=[m[0] for m in SPLIT_MUT])
def test_split_mutants_caught(tag, repl, split, monkeypatch, tmp_path):
    M = mutant("steps", repl, tag="st_" + tag)
    assert caught(check_split, M, monkeypatch, tmp_path, split), f"мутант {tag} не пойман"


def _fit_ref(cx, tr, n, seed=42):
    m = xgb.XGBRegressor(tree_method="hist", max_bin=256, n_jobs=1, verbosity=0, random_state=seed, n_estimators=int(n), **HP1)
    m.fit(cx.X[tr], np.log(cx.y[tr] + 1e-10), verbose=False)
    return m


def _ref_n(cx, tr, va, cap, patience):
    """Независимый оракул числа деревьев: кривая rmse валидации без ES; лучший шаг — строгое улучшение, остановка при t − best ≥ patience."""
    m = xgb.XGBRegressor(tree_method="hist", max_bin=256, n_jobs=1, verbosity=0, random_state=42, n_estimators=cap, **HP1)
    m.fit(cx.X[tr], np.log(cx.y[tr] + 1e-10), eval_set=[(cx.X[va], np.log(cx.y[va] + 1e-10))], verbose=False)
    c = m.evals_result()["validation_0"]["rmse"]
    best = 0
    for t in range(1, len(c)):
        if c[t] < c[best]:
            best = t
        elif t - best >= patience:
            break
    return best + 1


def check_iteration(M, mp, tmp) -> None:
    """D-3: прогноз по n деревьям = модель, обученная ровно на n деревьях (независимая подгонка), а не по хвосту patience."""
    cx, rec, r = _run(M, mp, tmp, "p1")
    n, (tr, _) = r["n"], rec["es"][0]
    te = r["idx"]
    full = M.fit_n(cx.X, np.log(cx.y + 1e-10), tr, HP1, 42, 30)
    assert np.allclose(M.predict(full, cx.X, te, 10), _fit_ref(cx, tr, 10).predict(cx.X[te]), atol=1e-6), "predict(n=10) ≠ модель из 10 деревьев"
    assert not np.allclose(M.predict(full, cx.X, te, 10), full.predict(cx.X[te]), atol=1e-6)
    assert 0 < n < 30, f"ES не сработала (n={n}): тест не различает хвост patience"
    assert n == _ref_n(cx, tr, rec["es"][0][1], 30, 5), "n ≠ best_iteration + 1 по независимому разбору кривой rmse"
    assert np.allclose(np.log(r["F0"]), _fit_ref(cx, tr, n).predict(cx.X[te]), atol=1e-6), "F0 шага ≠ прогноз по best_iteration+1 деревьям"


def test_iteration_honest(monkeypatch, tmp_path):
    check_iteration(real("steps"), monkeypatch, tmp_path)


ITER_MUT = [
    ("range_plus_one", ("iteration_range=(0, int(n))", "iteration_range=(0, int(n) + 1)")),
    ("range_minus_one", ("iteration_range=(0, int(n))", "iteration_range=(0, int(n) - 1)")),
    ("no_range", ("return m.predict(X[idx], iteration_range=(0, int(n)))", "return m.predict(X[idx])")),
    ("n_is_best_iteration", ("return m, int(m.best_iteration) + 1, float(m.best_score)", "return m, int(m.best_iteration), float(m.best_score)")),
    ("step_predicts_all_trees", ('predict(m, ctx.X, te, n), te), "n": n, "hp": hp}\n    allp',
                                'predict(m, ctx.X, te, m.get_booster().num_boosted_rounds()), te), "n": n, "hp": hp}\n    allp')),
]


@pytest.mark.parametrize("tag,repl", ITER_MUT, ids=[m[0] for m in ITER_MUT])
def test_iteration_mutants_caught(tag, repl, monkeypatch, tmp_path):
    M = mutant("steps", repl, tag="st_it_" + tag)
    assert caught(check_iteration, M, monkeypatch, tmp_path), f"мутант {tag} не пойман"
