"""Помощники тестов T3C10H22: мутанты (копии модулей t3c10h22 во временном каталоге), синтетический мир h22 и независимый эталон шага.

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
PKG = ROOT / "models_v2/gl3v/t3c10h22"
MUT_DIR = Path(os.environ.get("GL3V_T3C10H22_MUT_DIR", str(Path(tempfile.gettempdir()) / "gl3v_t3c10h22_mut")))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.t3 import core, eng  # noqa: E402

H, NTREES = 22, 150


def mutant(name: str, *repl: tuple, tag: str = "m"):
    """Копия модуля t3c10h22.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз."""
    src = (PKG / f"{name}.py").read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t3c10h22_mut_{name}_{safe}", path)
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
    p = {"n_estimators": n, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 20, "subsample": 1.0,
         "colsample_bytree": 1.0, "reg_alpha": 0.0, "reg_lambda": 1.0, "verbosity": -1, **kw}
    monkeypatch.setattr(core, "load_params", lambda h: dict(p))
    return p


def world(h: int = H, seed: int = 0, tickers=("AAA", "BBB", "CCC"), start="2014-01-01", end="2021-12-31"):
    """(pr, X, y): пары (date, ticker, y, tp = дата t+h по строкам бумаги), 3 признака, цель ln(y + eps) с сигналом и шумом."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range(start, end)
    parts = []
    for k, t in enumerate(tickers):
        x = rng.normal(size=(len(d), 3))
        y = np.exp(-8 + 0.2 * k + 0.8 * x[:, 0] + 0.6 * rng.normal(size=len(d)))
        g = pd.DataFrame({"date": d, "ticker": t, "y": y, "x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2]})
        g["tp"] = g["date"].shift(-h)
        parts.append(g.iloc[:-h])
    pr = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    return pr, pr[["x0", "x1", "x2"]].to_numpy(float), np.log(pr["y"].to_numpy(float) + eng.EPS)


def spec_p(n: int = NTREES) -> dict:
    return eng.mk(split="P", esy=1, hp={}, hp_by_year={}, ntrees=[n])


def oracle(pr, X, y, Y: int, spec: dict, seed: int, h: int = H) -> dict:
    """Независимый эталон шага Y (не через код t3c10h22): NOES — обучение t⁺ ≤ 31.12.(Y−2); Y1 — все пары t⁺ ≤ 31.12.(Y−1); n = n_json, без ES."""
    cut1, cut2 = pd.Timestamp(Y - 1, 12, 31), pd.Timestamp(Y - 2, 12, 31)
    fit = np.flatnonzero((pr["tp"] <= cut2).to_numpy())
    ref = np.flatnonzero((pr["tp"] <= cut1).to_numpy())
    test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
    (n,) = spec["ntrees"]
    out = {"n_ref": len(ref), "n_fit": len(fit)}
    for k, idx in (("noes", fit), ("y1", ref)):
        m = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y, n)).fit(X[idx], y[idx])
        out[k] = np.clip(np.exp(m.predict(X[test])), eng.EPS, None)
        out[k + "_trees"] = int(m.booster_.num_trees())
    return out
