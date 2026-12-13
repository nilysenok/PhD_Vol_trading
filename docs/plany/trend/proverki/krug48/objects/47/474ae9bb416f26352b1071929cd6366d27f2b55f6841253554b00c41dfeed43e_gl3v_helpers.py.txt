"""Помощники тестов общего модуля gl3v (L0-T): мутанты — копии модулей в scratchpad, основное дерево не меняется."""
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
COMMON = ROOT / "models_v2/gl3v/common"
MUT_DIR = Path(os.environ.get(
    "GL3V_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/L0T/mut"))
SLOW = os.environ.get("GL3V_SLOW") == "1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def real(name: str):
    """Настоящий модуль models_v2.gl3v.common.<name>."""
    return importlib.import_module(f"models_v2.gl3v.common.{name}")


def mutant(name: str, *repl: tuple[str, str], tag: str = "m"):
    """Копия модуля `name` с подменами (old, new) в MUT_DIR; каждое old обязано встретиться ровно один раз.

    Модули data/wf/stats/evalq/reestr не импортируют соседей, поэтому копия самодостаточна;
    ROOT в копии указывает на настоящий корень репозитория (для чтения реальных данных).
    """
    src = (COMMON / f"{name}.py").read_text(encoding="utf-8")
    src = src.replace("ROOT = Path(__file__).resolve().parents[3]", f"ROOT = Path({str(ROOT)!r})")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_mut_{name}_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def panel_pairs(n_days: int = 900, start: str = "2017-01-02", lead: int = 5) -> pd.DataFrame:
    """Синтетические пары (date, ticker, tp): одна бумага, будни; tp = дата через `lead` строк."""
    d = pd.bdate_range(start, periods=n_days)
    pr = pd.DataFrame({"date": d, "ticker": "AFLT"})
    pr["tp"] = pr["date"].shift(-lead)
    return pr.dropna(subset=["tp"]).reset_index(drop=True)


def loss_frame(T: int = 120, n: int = 3, seed: int = 0, shift: float = 0.0, rho: float = 0.0) -> pd.DataFrame:
    """L: date, ticker, year, base, alt; alt = base − shift + шум (shift > 0 — alt лучше); общий AR(1) по дням."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=T)
    e = rng.normal(size=T)
    common = np.zeros(T)
    for t in range(T):
        common[t] = (rho * common[t - 1] if t else 0.0) + e[t]
    rows = []
    for j in range(n):
        b = 1.0 + common + 0.3 * rng.normal(size=T)
        rows.append(pd.DataFrame({"date": dates, "ticker": f"T{j}", "base": b,
                                  "alt": b - shift + 0.2 * rng.normal(size=T)}))
    L = pd.concat(rows, ignore_index=True)
    L["year"] = L["date"].dt.year
    return L
