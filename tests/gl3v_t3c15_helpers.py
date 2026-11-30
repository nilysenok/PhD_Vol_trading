"""Помощники тестов T3C15: мутанты (копии модулей t3c15 во временном каталоге), синтетические кадры разбора.
Основное дерево, боевой реестр и боевые отчёты тестами не пишутся (№ 222 (г)); реальные ряды только читаются."""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "models_v2/gl3v/t3c15"
MUT_DIR = Path(os.environ.get("GL3V_T3C15_MUT_DIR", str(Path(tempfile.gettempdir()) / "gl3v_t3c15_mut")))


def mutant(name: str, *repl: tuple, tag: str = "m"):
    """Копия модуля t3c15.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз."""
    src = (PKG / f"{name}.py").read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t3c15_mut_{name}_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def caught(check, mod) -> bool:
    """True, если проверка `check(mod)` упала (мутант пойман)."""
    try:
        check(mod)
    except (AssertionError, KeyError, SystemExit):
        return True
    return False


def frame17(n_dates: int = 6, seed: int = 3) -> pd.DataFrame:
    """Синтетический кадр (date, ticker, rv, f) из 17 бумаг в 2017 году: rv — случайные положительные, f = rv·exp(шум)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-03", periods=n_dates)
    rows = [(d, f"T{i:02d}", float(np.exp(rng.normal(-9, 0.3)))) for d in dates for i in range(17)]
    df = pd.DataFrame(rows, columns=["date", "ticker", "rv"])
    df["f"] = df["rv"] * np.exp(rng.normal(0, 0.2, len(df)))
    return df
