"""Помощники тестов T2-T (XGBoost, цикл 1): синтетические панели, подмена данных и путей, мутанты (копии модулей в scratchpad).

Основное дерево не меняется. Реальные ряды `data/regen/gl3v/T2/`, реестр и отчёты только читаются; запись — в tmp.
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
T2DIR = ROOT / "models_v2/gl3v/t2"
MUT_DIR = Path(os.environ.get(
    "GL3V_T2T_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/T2T"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.common import data  # noqa: E402

FEATS = ("f0", "f1", "f2", "f3")
JB = ["jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22"]
SMALL_HP = {"max_depth": 3, "learning_rate": 0.3, "subsample": 0.7, "colsample_bytree": 0.8, "min_child_weight": 1,
            "reg_alpha": 0.0, "reg_lambda": 1.0, "gamma": 0.0}


def real(name: str):
    """Настоящий модуль models_v2.gl3v.t2.<name>."""
    return importlib.import_module(f"models_v2.gl3v.t2.{name}")


def mutant(name: str, *repl: tuple[str, str], tag: str = "m"):
    """Копия модуля t2.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз. Соседние модули — настоящие."""
    src = (T2DIR / f"{name}.py").read_text(encoding="utf-8")
    src = src.replace("ROOT = Path(__file__).resolve().parents[3]", f"ROOT = Path({str(ROOT)!r})")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t2_mut_{name}_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def caught(check, *args, **kw) -> bool:
    """True, если проверка `check` упала на AssertionError (мутант пойман)."""
    try:
        check(*args, **kw)
    except AssertionError:
        return True
    return False


def raises(fn, *args, **kw) -> bool:
    """True, если fn бросил AssertionError (защита сработала); иначе False."""
    try:
        fn(*args, **kw)
    except AssertionError:
        return True
    return False


def synth_panel(seed: int = 0, tickers=("AAA", "BBB", "CCC"), start="2014-06-02", end="2021-12-31") -> pd.DataFrame:
    """Панель шкалы О без файлов: date, ticker, rv, f0…f3 (f0 информативен), блок скачков, rv_d0/w0/m0, y/yc/tp для h = 1, 5, 22."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range(start, end)
    parts = []
    for k, t in enumerate(tickers):
        ln = np.zeros(len(d))
        for i in range(1, len(d)):
            ln[i] = 0.9 * ln[i - 1] + 0.3 * rng.normal()
        rv = np.exp(-8 + 0.3 * k + ln)
        g = pd.DataFrame({"date": d, "ticker": t, "rv": rv, "f0": ln + 0.1 * rng.normal(size=len(d))})
        for c in FEATS[1:]:
            g[c] = rng.normal(size=len(d))
        for c in JB:
            g[c] = rv * rng.uniform(0.05, 0.4, len(d))
        parts.append(g)
    p = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    return data._add_targets(p)


def make_ctx(mp, panel: pd.DataFrame, h: int = 5, feat: str = "mix", extra: bool = False, cols8: bool = False, ctx_mod=None):
    """Ctx на подменённой панели: data.load/feature_names и core.x0_order подменены (файлы не читаются)."""
    core = real("core")
    mp.setattr(data, "load", lambda scope, features="diss", fill=None, days_since=False: panel.copy())
    mp.setattr(data, "feature_names", lambda features="diss", days_since=False: list(FEATS))
    keys = panel[["date", "ticker"]].sort_values("date", kind="stable").reset_index(drop=True)
    keys["rank"] = np.arange(len(keys))
    mp.setattr(core, "x0_order", lambda: keys)
    return (ctx_mod or real("ctx")).Ctx(h, feat, extra, cols8)


def fast_env(mp, tmp: Path, *mods, cap: int = 40, patience: int = 5) -> None:
    """Маленькие деревья, кэш и выходы — в tmp (steps настоящий и копии `mods`); реальные ряды T2 не трогаются."""
    st, store = real("steps"), real("store")
    for m in {st, *mods}:
        mp.setattr(m, "CAP", cap)
        mp.setattr(m, "PATIENCE", patience)
        mp.setattr(m, "CACHE", tmp / "cache")
        mp.setattr(m, "OUT", tmp)
        mp.setattr(m, "json_cap", lambda h: 30)
        mp.setattr(m, "hp_json", lambda h: dict(SMALL_HP))
    mp.setattr(store, "OUT", tmp)


def end_of(year: int) -> np.datetime64:
    return np.datetime64(pd.Timestamp(int(year), 12, 31))
