"""Помощники тестов T4 цикла 2 (Р3-T4P): синтетический кадр пар h5 и мутанты — копии модулей `t4c2` в scratchpad.

Основное дерево не меняется; реальные ряды только читаются; запись — в tmp.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "models_v2/gl3v/t4c2"
MUT_DIR = Path(os.environ.get(
    "GL3V_T4C2_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3T4P"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def real(name: str):
    return importlib.import_module(f"models_v2.gl3v.t4c2.{name}")


def mutant(name: str, *repl: tuple[str, str], tag: str = "m", bind: dict | None = None):
    """Копия модуля t4c2.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз."""
    src = (PKG / f"{name}.py").read_text(encoding="utf-8")
    src = src.replace("ROOT = Path(__file__).resolve().parents[3]", f"ROOT = Path({str(ROOT)!r})")
    src = src.replace("Path(__file__).parent", f"Path({str(PKG)!r})")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t4c2_mut_{name}_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    for k, v in (bind or {}).items():
        setattr(mod, k, v)
    return mod


def caught(check, *args, **kw) -> bool:
    """True, если проверка упала на AssertionError (мутант пойман)."""
    try:
        check(*args, **kw)
    except AssertionError:
        return True
    return False


def synth_frame(seed: int = 0, tickers=("AAA", "BBB", "CCC"), h: int = 5) -> pd.DataFrame:
    """Кадр пар в формате `chan.frame`: date, ticker, y, tp (= дата + h рабочих дней, tp ≤ 2021-12-31), lh/lx/ll (ln каналов), lx42, ll42."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2017-01-02", "2021-12-31")
    parts = []
    for k, t in enumerate(tickers):
        ln = np.zeros(len(d))
        for i in range(1, len(d)):
            ln[i] = 0.9 * ln[i - 1] + 0.3 * rng.normal()
        rv = np.exp(-8 + 0.2 * k + ln)
        n = len(d) - h
        g = pd.DataFrame({"date": d[:n], "ticker": t, "y": rv[h:h + n], "tp": d[h:h + n]})
        lt = np.log(g["y"].to_numpy())
        for c, sd in (("lh", 0.25), ("lx", 0.4), ("ll", 0.6)):
            g[c] = lt + sd * rng.normal(size=n)
        g["lx42"], g["ll42"] = g["lx"] + 0.01, g["ll"] - 0.01
        parts.append(g)
    return pd.concat(parts).sort_values(["date", "ticker"]).reset_index(drop=True)


def perturbed(fr: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp, seed: int = 1) -> pd.DataFrame:
    """Копия кадра: цели пар с t⁺ ≥ t0 и каналы строк date ≥ t1 заменены случайными (известное только после t1)."""
    rng = np.random.default_rng(seed)
    f2 = fr.copy()
    closed, fut = (fr["tp"] >= t0).to_numpy(), (fr["date"] >= t1).to_numpy()
    f2.loc[closed, "y"] = rng.uniform(1e-5, 1e-3, int(closed.sum()))
    for c in ("lh", "lx", "ll", "lx42", "ll42"):
        v = f2[c].to_numpy(float).copy()
        v[fut] = rng.normal(-8, 1, int(fut.sum()))
        f2[c] = v
    return f2
