"""Помощники тестов T3C12: мутанты (копии модулей t3c12 во временном каталоге), синтетический мир и независимый эталон шага.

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
PKG = ROOT / "models_v2/gl3v/t3c12"
MUT_DIR = Path(os.environ.get("GL3V_T3C12_MUT_DIR", str(Path(tempfile.gettempdir()) / "gl3v_t3c12_mut")))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.t3 import core, eng  # noqa: E402

NTREES, COLS = 120, ["rv", "x1", "x2", "x3"]
OWN = ("rv", "x1")  # «собственные» признаки синтетического мира


def mutant(name: str, *repl: tuple, tag: str = "m"):
    """Копия модуля t3c12.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз."""
    src = (PKG / f"{name}.py").read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t3c12_mut_{name}_{safe}", path)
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


def patch_own(monkeypatch) -> None:
    """В синтетическом мире «собственные» признаки — rv и x1 (2 из 4), число собственных — 2."""
    from models_v2.gl3v.common import data
    from models_v2.gl3v.t3c12 import spec as S
    monkeypatch.setattr(data, "OWN_FEATURES", OWN)
    monkeypatch.setattr(S, "N_OWN", len(OWN))


def world(h: int = 22, seed: int = 0, tickers=("AAA", "BBB", "CCC"), starts=("2014-01-01", "2015-06-01", "2016-01-01"), end="2021-12-31"):
    """(pr, X, y): пары (date, ticker, y, tp = дата t+h по строкам бумаги), признаки rv, x1 (несут сигнал), x2, x3 (шум); столбцы признаков есть и в pr."""
    rng = np.random.default_rng(seed)
    parts = []
    for k, (t, st) in enumerate(zip(tickers, starts)):
        d = pd.bdate_range(st, end)
        x = rng.normal(size=(len(d), 4))
        y = np.exp(-8 + 0.2 * k + 0.8 * x[:, 0] + 0.5 * x[:, 1] + 0.6 * rng.normal(size=len(d)))
        g = pd.DataFrame({"date": d, "ticker": t, "y": y, "rv": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "x3": x[:, 3]})
        g["tp"] = g["date"].shift(-h)
        parts.append(g.iloc[:-h])
    pr = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    return pr, pr[COLS].to_numpy(float), np.log(pr["y"].to_numpy(float) + eng.EPS)


def spec22(n: int = NTREES) -> dict:
    return eng.mk(split="P", esy=1, hp={}, hp_by_year={}, ntrees=[n])


def spec1() -> dict:
    return eng.mk(split="P", esy=1, hp={}, hp_by_year={}, ntrees=None)


def oracle(pr, X, y, Y: int, spec: dict, seed: int, h: int, cols_idx) -> dict:
    """Независимый эталон шага Y на столбцах `cols_idx`: обучение — пары t⁺ ≤ 31.12.(Y−2), блок ES (h1) — год Y−1 с t⁺ ≤ 31.12.(Y−1); тест — год Y."""
    cut1, cut2 = pd.Timestamp(Y - 1, 12, 31), pd.Timestamp(Y - 2, 12, 31)
    fit = np.flatnonzero((pr["tp"] <= cut2).to_numpy())
    test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
    es = np.flatnonzero(((pr["date"].dt.year == Y - 1) & (pr["tp"] <= cut1)).to_numpy())
    Xs = X[:, list(cols_idx)]
    pred = lambda m, ix: np.clip(np.exp(m.predict(Xs[ix])), eng.EPS, None)
    if spec["ntrees"]:
        m = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y, spec["ntrees"][0])).fit(Xs[fit], y[fit])
        return {"f": pred(m, test), "trees": int(m.booster_.num_trees()), "n_fit": len(fit)}
    m = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y)).fit(Xs[fit], y[fit], eval_set=[(Xs[es], y[es])], callbacks=[lgb.early_stopping(core.PATIENCE, verbose=False)])
    return {"f": pred(m, test), "f_es": pred(m, es), "bi": int(m.best_iteration_ or 0), "n_fit": len(fit)}
