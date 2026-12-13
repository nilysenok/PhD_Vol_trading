"""Помощники тестов T4-T (гибрид, цикл 1): синтетический кадр пар, мутанты (копии модулей в scratchpad).

Основное дерево не меняется. Реальные ряды `data/regen/gl3v/T4/`, реестр и отчёты только читаются; запись — в tmp.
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
T4DIR = ROOT / "models_v2/gl3v/t4"
MUT_DIR = Path(os.environ.get(
    "GL3V_T4T_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/T4T"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATE = ["e", "xW", "xWs", "xWp", "z1", "z2", "z3", "xD", "xDr"]


def real(name: str):
    return importlib.import_module(f"models_v2.gl3v.t4.{name}")


def mutant(name: str, *repl: tuple[str, str], tag: str = "m", bind: dict | None = None):
    """Копия модуля t4.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз.
    bind — {атрибут: объект} подставляется в копию после загрузки (например, мутантный соседний модуль)."""
    src = (T4DIR / f"{name}.py").read_text(encoding="utf-8")
    src = src.replace("ROOT = Path(__file__).resolve().parents[3]", f"ROOT = Path({str(ROOT)!r})")
    src = src.replace("Path(__file__).parent", f"Path({str(T4DIR)!r})")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t4_mut_{name}_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    for k, v in (bind or {}).items():
        setattr(mod, k, v)
    return mod


def caught(check, *args, **kw) -> bool:
    """True, если проверка `check` упала на AssertionError (мутант пойман)."""
    try:
        check(*args, **kw)
    except AssertionError:
        return True
    return False


def synth_frame(seed: int = 0, tickers=("AAA", "BBB", "CCC"), h: int = 5) -> pd.DataFrame:
    """Кадр пар шкалы С как у `c1_ladder.make_frame`: date, ticker, y, tp, прогнозы каналов (ln, смещены вниз — множитель L1 нужен),
    состояния M10 и ln-признаки HAR. RangeIndex, порядок (date, ticker). tp = дата t + h рабочих дней; строки с tp > 2021-12-31 нет."""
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
        for c, b in (("lh", 0.0), ("lx", 0.05), ("ll", -0.05)):
            g[c] = lt + b - 0.3 + 0.4 * rng.normal(size=n)
        g["lx42"], g["ll42"] = g["lx"] + 0.01, g["ll"] - 0.01
        g["e"] = (rng.uniform(size=n) < 0.2).astype(int)
        for c in STATE[1:]:
            g[c] = 0.3 * (lt - lt.mean()) + rng.normal(size=n)
        for c in ("ln_d0", "ln_w0", "ln_m0"):
            g[c] = np.log(rv[:n]) + 0.1 * rng.normal(size=n)
        g["rvc"], g["lg"] = rv[:n], np.log(rv[:n])
        parts.append(g)
    return pd.concat(parts).sort_values(["date", "ticker"]).reset_index(drop=True)


def channels_of(fr: pd.DataFrame) -> dict:
    return {"H": fr["lh"].to_numpy(float), "X": fr["lx"].to_numpy(float), "L": fr["ll"].to_numpy(float)}


def perturbed(fr: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp, seed: int = 1) -> pd.DataFrame:
    """Копия кадра: цели пар с t⁺ ≥ t0 и всё, что известно после t1 (строки date ≥ t1: состояния, каналы), заменены случайными."""
    rng = np.random.default_rng(seed)
    f2 = fr.copy()
    closed, fut = (fr["tp"] >= t0).to_numpy(), (fr["date"] >= t1).to_numpy()
    f2.loc[closed, "y"] = rng.uniform(1e-5, 1e-3, int(closed.sum()))
    for c in [c for c in ["lh", "lx", "ll", "lx42", "ll42", "ln_d0", "ln_w0", "ln_m0", *STATE] if c in f2.columns]:
        v = f2[c].to_numpy(float).copy()
        v[fut] = rng.integers(0, 2, int(fut.sum())) if c == "e" else rng.normal(-8 if c.startswith(("l", "ln")) else 0, 1, int(fut.sum()))
        f2[c] = v.astype(int) if c == "e" else v
    return f2
