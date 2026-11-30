"""Помощники тестов T3C14: мутанты (копии модулей t3c14 во временном каталоге), синтетический мир h1 с рядами g5, g22, независимый эталон шага (в т. ч. TR).
Основное дерево, боевой реестр и боевые решения тестами не пишутся (№ 222 (г)); реальные ряды только читаются."""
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

from models_v2.gl3v.t3 import core, eng
from tests.gl3v_t3c12_helpers import COLS, OWN, ROOT, caught, oracle, patch_params, spec1, world  # noqa: F401

PKG = ROOT / "models_v2/gl3v/t3c14"
MUT_DIR = Path(os.environ.get("GL3V_T3C14_MUT_DIR", str(Path(tempfile.gettempdir()) / "gl3v_t3c14_mut")))
OWN_SYN = ("rv",)  # «15 входов» синтетического мира


def mutant(name: str, *repl: tuple, tag: str = "m"):
    """Копия модуля t3c14.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз."""
    src = (PKG / f"{name}.py").read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t3c14_mut_{name}_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def patch_own(monkeypatch) -> None:
    """В синтетическом мире «собственные» — rv и x1 (2 из 4), «15 входов h5» — rv (1)."""
    from models_v2.gl3v.common import data
    from models_v2.gl3v.t3c14 import spec as S
    monkeypatch.setattr(data, "OWN_FEATURES", OWN)
    monkeypatch.setattr(S, "N_OWN", len(OWN))
    monkeypatch.setattr(S, "OWN15", OWN_SYN)


def world14(seed: int = 5, start: str = "2016-01-01"):
    """(mat, g): синтетический мир h1 (pr, X, y) и ряды g5, g22 с `start`, несущие сигнал цели; mat — кортеж как у `c2core.matrix2`."""
    pr, X, y = world(1, seed=seed)
    rng = np.random.default_rng(seed + 100)
    g = pr.loc[pr["date"] >= start, ["date", "ticker"]].copy()
    g["g5"] = y[g.index] + 0.3 * rng.normal(size=len(g))
    g["g22"] = y[g.index] + 0.5 * rng.normal(size=len(g))
    return (pr, X, y, None, None, COLS), g.reset_index(drop=True)


def expected_extra(pr: pd.DataFrame, g: pd.DataFrame, extra: tuple) -> np.ndarray:
    """Независимое соединение по словарю (date, ticker) → значение."""
    out = []
    for c in extra:
        d = {(a, b): v for a, b, v in zip(g["date"], g["ticker"], g[c])}
        out.append([d.get((a, b), np.nan) for a, b in zip(pr["date"], pr["ticker"])])
    return np.array(out, float).T


def oracle_refit(pr, X, y, Y: int, spec: dict, seed: int, cols_idx) -> dict:
    """Независимый эталон TR: первая модель — как `oracle` (ES по блоку Y−1), финальная — на всех парах t⁺ ≤ 31.12.(Y−1) с n = best_iteration деревьев."""
    o = oracle(pr, X, y, Y, spec, seed, 1, cols_idx)
    cut = pd.Timestamp(Y - 1, 12, 31)
    ref = np.flatnonzero((pr["tp"] <= cut).to_numpy())
    test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
    Xs = X[:, list(cols_idx)]
    m = lgb.LGBMRegressor(**eng._params(spec, 1, seed, Y, max(1, o["bi"]))).fit(Xs[ref], y[ref])
    return {"f": np.clip(np.exp(m.predict(Xs[test])), eng.EPS, None), "f_es": o["f_es"], "n_ref": len(ref), "bi": o["bi"]}
