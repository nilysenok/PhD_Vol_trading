"""Помощники тестов T4 цикла 3 (Р4-T4C3): синтетический кадр шкалы О с режимом r, мутанты — копии модулей `t4c3` в scratchpad, мутация «закрыто + 1» через шаги.

Основное дерево не меняется; реальные ряды и склад M10 здесь не читаются; запись — только в scratchpad.
"""
from __future__ import annotations

import importlib
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tests import gl3v_t4c2_helpers as H2

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "models_v2/gl3v/t4c3"
MUT_DIR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R4T4C3")
T0, T1 = pd.Timestamp("2019-07-01"), pd.Timestamp("2019-08-01")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
caught = H2.caught


def real(name: str):
    return importlib.import_module(f"models_v2.gl3v.t4c3.{name}")


def mutant(name: str, *repl: tuple[str, str], tag: str = "m"):
    """Копия модуля t4c3.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз."""
    src = (PKG / f"{name}.py").read_text(encoding="utf-8")
    src = src.replace("Path(__file__).parent", f"Path({str(PKG)!r})")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t4c3_mut_{name}_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def synth(seed: int = 0, tickers=("AAA", "BBB", "CCC")) -> pd.DataFrame:
    """Кадр шкалы О (формат `frame.full_frame`) + режим r (PIT: функция цен до даты d) и состояния xD, xDr."""
    fr = H2.synth_frame(seed, tickers)
    rng = np.random.default_rng(seed + 5)
    lt = pd.Series(np.log(fr["y"].to_numpy()))
    d0 = lt.groupby(fr["ticker"].to_numpy()).shift(5)
    s = d0.groupby(fr["ticker"].to_numpy())
    fr["r"] = (s.transform(lambda x: x.rolling(5, min_periods=5).mean() - x.rolling(22, min_periods=22).mean())).to_numpy()
    fr["xD"], fr["xDr"] = rng.normal(size=len(fr)), rng.normal(size=len(fr))
    return fr


def steps_of(fr: pd.DataFrame) -> list:
    return real("steps").S.steps_of(fr)


def closed_plus_one(fr: pd.DataFrame, steps: list) -> list:
    """Мутация «закрыто + 1»: обучение месяца — все пары с датой d < начала месяца (в том числе с t⁺ внутри месяца)."""
    return [st._replace(train=np.flatnonzero((fr["date"] < st.start).to_numpy())) for st in steps]


def perturbed(fr: pd.DataFrame, t0=T0, t1=T1, seed: int = 1) -> pd.DataFrame:
    """Цели пар t⁺ ≥ t0, каналы и режим строк date ≥ t1 заменены случайными: то, что известно только после t1."""
    f2 = H2.perturbed(fr, t0, t1, seed)
    fut = (fr["date"] >= t1).to_numpy()
    r = f2["r"].to_numpy(float).copy()
    r[fut] = np.random.default_rng(seed + 9).normal(0, 1, int(fut.sum()))
    f2["r"] = r
    return f2


def channels(fr: pd.DataFrame) -> dict:
    return {"geo": {"H": fr["lh"].to_numpy(float), "X": fr["lx"].to_numpy(float), "L": fr["ll"].to_numpy(float)},
            "s42": {"H": fr["lh"].to_numpy(float), "X": fr["lx42"].to_numpy(float), "L": fr["ll42"].to_numpy(float)}}
