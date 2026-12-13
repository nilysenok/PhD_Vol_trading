"""Помощники тестов T1-T (HAR-J, цикл 1): синтетические панели и мутанты (копии модулей в scratchpad).

Основное дерево не меняется. Реальные ряды `data/regen/gl3v/T1/` и реестр только читаются; запись — в tmp.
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
T1DIR = ROOT / "models_v2/gl3v/t1"
MUT_DIR = Path(os.environ.get(
    "GL3V_T1T_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/T1T"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.common import data  # noqa: E402

JB = ["jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22"]


def real(name: str):
    """Настоящий модуль models_v2.gl3v.t1.<name>."""
    return importlib.import_module(f"models_v2.gl3v.t1.{name}")


def mutant(name: str, *repl: tuple[str, str], tag: str = "m"):
    """Копия модуля t1.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз.
    Копия лежит в MUT_DIR; соседние модули импортируются настоящие."""
    src = (T1DIR / f"{name}.py").read_text(encoding="utf-8")
    src = src.replace("ROOT = Path(__file__).resolve().parents[3]", f"ROOT = Path({str(ROOT)!r})")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t1_mut_{name}_{safe}", path)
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


def synth_panel(seed: int = 0, tickers=("AAA", "BBB", "CCC"), start="2014-06-02", end="2021-12-31") -> pd.DataFrame:
    """Панель шкалы О (как data.load, без чтения файлов): date, ticker, rv, rv_d/w/m (RV t−1 и окна), блок скачков, цели y/tp."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range(start, end)
    parts = []
    for k, t in enumerate(tickers):
        ln = np.zeros(len(d))
        for i in range(1, len(d)):
            ln[i] = 0.85 * ln[i - 1] + 0.4 * rng.normal()
        rv = np.exp(-8 + 0.3 * k + ln)
        g = pd.DataFrame({"date": d, "ticker": t, "rv": rv})
        g["rv_d"] = g["rv"].shift(1)
        g["rv_w"] = g["rv"].rolling(5).mean().shift(1)
        g["rv_m"] = g["rv"].rolling(22).mean().shift(1)
        for c in ("rv_d", "rv_w", "rv_m"):
            g[c] = g[c].fillna(g["rv"])
        for c in JB:
            g[c] = rv * rng.uniform(0.05, 0.4, len(d))
        parts.append(g)
    p = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    return data._add_targets(p)


def set_panel(mod, panel: pd.DataFrame) -> None:
    """Подменяет панель dev в модуле engine (или копии) и сбрасывает кэш прогнозов."""
    mod._PANELS.clear()
    mod._PANELS["dev"] = panel
    mod._BASE.clear()


def perturb_targets(panel: pd.DataFrame, h: int, mask: pd.Series, factor: float = 7.0) -> pd.DataFrame:
    """Копия панели, где цель y{h} строк `mask` умножена на factor; признаки (rv, rv_d …) не тронуты."""
    q = panel.copy()
    q.loc[mask, f"y{h}"] = q.loc[mask, f"y{h}"] * factor
    return q


def k3_frame(rows: list) -> pd.DataFrame:
    """Кадр для apply_k3: rows — (date, ticker, e); y = exp(e), lnf = 0, tp = date + 1 день."""
    d = pd.to_datetime([r[0] for r in rows])
    return pd.DataFrame({"date": d, "ticker": [r[1] for r in rows], "tp": d + pd.Timedelta(days=1),
                         "y": np.exp([float(r[2]) for r in rows]), "lnf": 0.0})
