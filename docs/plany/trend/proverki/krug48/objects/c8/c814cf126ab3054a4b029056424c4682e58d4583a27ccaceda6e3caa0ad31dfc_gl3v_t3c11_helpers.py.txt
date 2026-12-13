"""Помощники тестов T3C11: мутанты (копии модулей t3c11 во временном каталоге), синтетический мир и независимый эталон шага.

Основное дерево не меняется; боевой реестр и боевые решения тестами не пишутся (№ 222 (г)); реальные ряды только читаются.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import tempfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "models_v2/gl3v/t3c11"
MUT_DIR = Path(os.environ.get("GL3V_T3C11_MUT_DIR", str(Path(tempfile.gettempdir()) / "gl3v_t3c11_mut")))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.t3 import core, eng  # noqa: E402
from models_v2.gl3v.t3c7 import fit as f7  # noqa: E402

NTREES, COLS = 120, ["rv", "x1", "x2"]


def mutant(name: str, *repl: tuple, tag: str = "m"):
    """Копия модуля t3c11.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз."""
    src = (PKG / f"{name}.py").read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t3c11_mut_{name}_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def caught(check, *args, **kw) -> bool:
    """True, если проверка упала на AssertionError (мутант пойман)."""
    try:
        check(*args, **kw)
    except AssertionError:
        return True
    return False


def patch_params(monkeypatch, n: int = NTREES, **kw) -> dict:
    p = {"n_estimators": n, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 20, "subsample": 1.0, "colsample_bytree": 1.0,
         "reg_alpha": 0.0, "reg_lambda": 1.0, "verbosity": -1, **kw}
    monkeypatch.setattr(core, "load_params", lambda h: dict(p))
    return p


def world(h: int = 22, seed: int = 0, tickers=("AAA", "BBB", "CCC"), starts=("2014-01-01", "2015-06-01", "2016-01-01"), end="2021-12-31", slope: float = 0.8):
    """(pr, X, y): пары (date, ticker, y, tp = дата t+h по строкам бумаги), признаки rv, x1, x2; у бумаг разная длина истории (для равных весов)."""
    rng = np.random.default_rng(seed)
    parts = []
    for k, (t, st) in enumerate(zip(tickers, starts)):
        d = pd.bdate_range(st, end)
        x = rng.normal(size=(len(d), 3))
        y = np.exp(-8 + 0.2 * k + slope * x[:, 0] + 0.6 * rng.normal(size=len(d)))
        g = pd.DataFrame({"date": d, "ticker": t, "y": y, "rv": x[:, 0], "x1": x[:, 1], "x2": x[:, 2]})
        g["tp"] = g["date"].shift(-h)
        parts.append(g.iloc[:-h])
    pr = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    return pr, pr[COLS].to_numpy(float), np.log(pr["y"].to_numpy(float) + eng.EPS)


def spec22(n: int = NTREES) -> dict:
    return eng.mk(split="P", esy=1, hp={}, hp_by_year={}, ntrees=[n])


def spec1() -> dict:
    return eng.mk(split="P", esy=1, hp={}, hp_by_year={}, ntrees=None)


def _obj(clip: float = 8.0):
    def f(y, p, w=None):
        r = np.exp(np.clip(y - p, -clip, clip))
        w = np.ones_like(r) if w is None else w
        return (1.0 - r) * w, r * w
    return f


def _w(pr, idx):
    tk = pr["ticker"].to_numpy()[idx]
    u, c = np.unique(tk, return_counts=True)
    cnt = dict(zip(u, c))
    return np.array([len(tk) / (len(u) * cnt[t]) for t in tk])


def _fit(pr, X, y, idx, p, ew, ql, mono, es=None):
    """Независимое обучение (не через t3c11)."""
    w = _w(pr, idx) if ew else None
    b = float(np.average(y[idx], weights=w)) if ql else 0.0
    p, kw = dict(p), {}
    if mono:
        p["monotone_constraints"] = [1 if c in f7.MONO else 0 for c in COLS]
    if ql:
        p.update(objective=_obj(), max_delta_step=2.0)
    if es is not None:
        kw = {"eval_set": [(X[es], y[es] - b)], "callbacks": [lgb.early_stopping(core.PATIENCE, verbose=False)]}
        if ew:
            kw["eval_sample_weight"] = [_w(pr, es)]
        if ql:
            p["metric"] = "None"
            kw["eval_metric"] = lambda yt, yp, w=None: ("qlike", float(np.average(np.exp(np.clip(yt - yp, -50, 50)) - np.clip(yt - yp, -50, 50) - 1.0, weights=w)), False)
    return lgb.LGBMRegressor(**p).fit(X[idx], (y - b)[idx], sample_weight=w, **kw), b


def oracle(pr, X, y, Y: int, spec: dict, seed: int, h: int, ew=False, ql=False, mono=False, refit=False) -> dict:
    """Независимый эталон шага Y: обучение — пары t⁺ ≤ 31.12.(Y−2) (первая модель; блок ES — год Y−1, h1), финальная — t⁺ ≤ 31.12.(Y−1)."""
    cut1, cut2 = pd.Timestamp(Y - 1, 12, 31), pd.Timestamp(Y - 2, 12, 31)
    fit = np.flatnonzero((pr["tp"] <= cut2).to_numpy())
    ref = np.flatnonzero((pr["tp"] <= cut1).to_numpy())
    test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
    es = np.flatnonzero(((pr["date"].dt.year == Y - 1) & (pr["tp"] <= cut1)).to_numpy())
    pred = lambda m, b, ix: np.clip(np.exp(m.predict(X[ix]) + b), eng.EPS, None)
    if spec["ntrees"]:
        m, b = _fit(pr, X, y, fit, eng._params(spec, h, seed, Y, spec["ntrees"][0]), ew, ql, mono)
        return {"f": pred(m, b, test), "trees": int(m.booster_.num_trees()), "n_fit": len(fit)}
    m, b = _fit(pr, X, y, fit, eng._params(spec, h, seed, Y), ew, ql, mono, es)
    out = {"f_es": pred(m, b, es), "bi": int(m.best_iteration_ or 0), "n_fit": len(fit), "n_ref": len(ref)}
    if refit:
        mf, bf = _fit(pr, X, y, ref, eng._params(spec, h, seed, Y, max(1, out["bi"])), ew, ql, mono)
        out |= {"f": pred(mf, bf, test), "trees": int(mf.booster_.num_trees())}
    else:
        out |= {"f": pred(m, b, test), "trees": int(m.booster_.num_trees())}
    return out
