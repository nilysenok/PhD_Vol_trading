"""Помощники тестов T3C10: мутанты (копии модулей t3c10 во временном каталоге), реестр во временном файле, синтетический мир и честный эталон шага.

Основное дерево не меняется; боевой реестр тестами не пишется (№ 222 (г)); реальные ряды только читаются.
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
PKG = ROOT / "models_v2/gl3v/t3c10"
MUT_DIR = Path(os.environ.get("GL3V_T3C10_MUT_DIR", str(Path(tempfile.gettempdir()) / "gl3v_t3c10_mut")))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.t3 import core, eng  # noqa: E402


def mutant(name: str, *repl: tuple, tag: str = "m"):
    """Копия модуля t3c10.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз."""
    src = (PKG / f"{name}.py").read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t3c10_mut_{name}_{safe}", path)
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


def patch_params(monkeypatch, n: int = 60, **kw) -> dict:
    p = {"n_estimators": n, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 20, "subsample": 1.0,
         "colsample_bytree": 1.0, "reg_alpha": 0.0, "reg_lambda": 1.0, "verbosity": -1, **kw}
    monkeypatch.setattr(core, "load_params", lambda h: dict(p))
    return p


def world(h: int = 1, seed: int = 0, tickers=("AAA", "BBB", "CCC"), start="2014-01-01", end="2021-12-31"):
    """(pr, X, y): пары (date, ticker, y, tp = дата t+h по строкам бумаги), 3 признака, цель ln(y + eps) с сигналом."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range(start, end)
    parts = []
    for k, t in enumerate(tickers):
        x = rng.normal(size=(len(d), 3))
        y = np.exp(-8 + 0.2 * k + 0.8 * x[:, 0] + 0.3 * rng.normal(size=len(d)))
        g = pd.DataFrame({"date": d, "ticker": t, "y": y, "x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2]})
        g["tp"] = g["date"].shift(-h)
        parts.append(g.iloc[:-h])
    pr = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    return pr, pr[["x0", "x1", "x2"]].to_numpy(float), np.log(pr["y"].to_numpy(float) + eng.EPS)


def spec_p() -> dict:
    return eng.mk(split="P", esy=1, hp={}, hp_by_year={})


def oracle(pr, X, y, Y: int, spec: dict, seed: int, h: int = 1) -> dict:
    """Независимый эталон шага Y (не через код t3c10): первая модель — t⁺ ≤ 31.12.(Y−2), ES — год Y−1; финальная — все пары t⁺ ≤ 31.12.(Y−1), n = best_iteration."""
    cut1, cut2 = pd.Timestamp(Y - 1, 12, 31), pd.Timestamp(Y - 2, 12, 31)
    fit = np.flatnonzero((pr["tp"] <= cut2).to_numpy())
    es = np.flatnonzero(((pr["date"].dt.year == Y - 1) & (pr["tp"] <= cut1)).to_numpy())
    ref = np.flatnonzero((pr["tp"] <= cut1).to_numpy())
    test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
    m = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y)).fit(X[fit], y[fit], eval_set=[(X[es], y[es])], callbacks=[lgb.early_stopping(core.PATIENCE, verbose=False)])
    bi = int(m.best_iteration_ or 0)
    mf = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y, max(1, bi))).fit(X[ref], y[ref])
    return {"bi": bi, "f_es": np.clip(np.exp(m.predict(X[es])), eng.EPS, None), "f_first": np.clip(np.exp(m.predict(X[test])), eng.EPS, None),
            "f_final": np.clip(np.exp(mf.predict(X[test])), eng.EPS, None), "n_ref": len(ref), "n_fit": len(fit)}
