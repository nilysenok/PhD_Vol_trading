"""Помощники тестов T3-T (LightGBM, цикл 1): синтетический мир, мутанты (копии модулей в scratchpad), патчи реестра.

Основное дерево не меняется. Реальные ряды `data/regen/gl3v/T3/` и реестр только читаются; запись — в tmp.
Обучение — настоящий LightGBM 1 поток на маленьких данных (n_estimators из `patch_params`).
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T3DIR = ROOT / "models_v2/gl3v/t3"
MUT_DIR = Path(os.environ.get(
    "GL3V_T3T_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/T3T"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.common import reestr as _reestr  # noqa: E402
from models_v2.gl3v.t3 import core, eng  # noqa: E402


def real(name: str):
    return importlib.import_module(f"models_v2.gl3v.t3.{name}")


def mutant(name: str, *repl: tuple[str, str], tag: str = "m"):
    """Копия модуля t3.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз."""
    src = (T3DIR / f"{name}.py").read_text(encoding="utf-8")
    src = src.replace("ROOT = Path(__file__).resolve().parents[3]", f"ROOT = Path({str(ROOT)!r})")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t3_mut_{name}_{safe}", path)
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


def patch_params(monkeypatch, n: int = 60, **kw) -> dict:
    """Маленькие HP вместо json диссертации (core.load_params); boosting/seed задаёт make_params."""
    p = {"n_estimators": n, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 20, "subsample": 1.0,
         "colsample_bytree": 1.0, "reg_alpha": 0.0, "reg_lambda": 1.0, "verbosity": -1, **kw}
    monkeypatch.setattr(core, "load_params", lambda h: dict(p))
    return p


def world(h: int = 5, seed: int = 0, signal: float = 1.0, tickers=("AAA", "BBB", "CCC"),
          start="2014-01-01", end="2021-12-31"):
    """(pr, X, ylog, cols) как eng.matrix: пары шкалы О (date, ticker, y, tp = дата t+h по строкам бумаги), 3 признака."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range(start, end)
    parts = []
    for k, t in enumerate(tickers):
        x = rng.normal(size=(len(d), 3))
        y = np.exp(-8 + 0.2 * k + signal * 0.8 * x[:, 0] + 0.3 * rng.normal(size=len(d)))
        g = pd.DataFrame({"date": d, "ticker": t, "y": y, "x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2]})
        g["tp"] = g["date"].shift(-h)
        parts.append(g.iloc[:-h])
    pr = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    cols = ["x0", "x1", "x2"]
    return pr, pr[cols].to_numpy(float), np.log(pr["y"].to_numpy(float) + eng.EPS), cols


def shuffle_targets(w, mask, seed: int = 1):
    """Копия мира, где цели строк `mask` переставлены между собой (X и tp не тронуты)."""
    pr, X, y, cols = w
    pr2, y2 = pr.copy(), y.copy()
    idx = np.flatnonzero(np.asarray(mask))
    perm = np.random.default_rng(seed).permutation(idx)
    y2[idx] = y[perm]
    pr2.loc[idx, "y"] = pr["y"].to_numpy()[perm]
    return pr2, X, y2, cols


def use_world(monkeypatch, mod, w) -> None:
    monkeypatch.setattr(mod, "matrix", lambda h, feat: w)


def reg_shim(tmp: Path):
    """Реестр в tmp: shim с register/record/read и путь файла (подмена `reestr` в stage, fstage …)."""
    reg = tmp / "REESTR.csv"
    shim = types.SimpleNamespace(
        register=lambda *a, **k: _reestr.register(*a, path=reg, **k),
        record=lambda *a, **k: _reestr.record(*a, path=reg, **k),
        read=lambda *a, **k: _reestr.read(reg), RegistryError=_reestr.RegistryError)
    return shim, reg


def reg_ids(reg: Path) -> set:
    return {r["id"] for r in _reestr.read(reg) if r["kind"] == "reg"}


def frame_of(w, k: float, years=range(2017, 2022)) -> pd.DataFrame:
    """Прогноз f = rv·k на строках мира с датой в `years` (формат evalq.align)."""
    pr = w[0]
    s = pr[pr["date"].dt.year.isin(list(years))]
    return pd.DataFrame({"date": s["date"].to_numpy(), "ticker": s["ticker"].to_numpy(), "rv": s["y"].to_numpy(),
                         "f": s["y"].to_numpy() * k})
