"""Помощники тестов T3C13: мутанты (копии модулей t3c13 во временном каталоге) и синтетический мир с рядом h5. Основное дерево и боевой реестр не меняются (№ 222 (г))."""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from tests.gl3v_t3c12_helpers import COLS, ROOT, caught, patch_params, world  # noqa: F401

PKG = ROOT / "models_v2/gl3v/t3c13"
MUT_DIR = Path(os.environ.get("GL3V_T3C13_MUT_DIR", str(Path(tempfile.gettempdir()) / "gl3v_t3c13_mut")))


def mutant(name: str, *repl: tuple, tag: str = "m"):
    """Копия модуля t3c13.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз."""
    src = (PKG / f"{name}.py").read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t3c13_mut_{name}_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def world13(seed: int = 5):
    """(mat, g5df): синтетический мир h22 (pr с rvm_raw) и ряд h5 с 2016-01-01, несущий сигнал цели. mat — кортеж как у `c2core.matrix2`."""
    pr, X, y = world(22, seed=seed)
    pr["rvm_raw"] = np.exp(-8 + 0.3 * pr["x2"].to_numpy())
    rng = np.random.default_rng(seed + 100)
    g = pr.loc[pr["date"] >= "2016-01-01", ["date", "ticker"]].copy()
    g["g5"] = y[g.index] + 0.3 * rng.normal(size=len(g))
    return (pr, X, y, None, None, COLS), g.reset_index(drop=True)
