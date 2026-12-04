"""Общие средства тестов xgbtik: синтетические панели и мутанты (копия пакета во временном каталоге).

Мутант: фрагмент кода заменяется в КОПИИ пакета; если фрагмент не найден — тест падает (мутация не применилась).
"""
from __future__ import annotations

import importlib
import itertools
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PKG = Path(__file__).resolve().parents[1] / "models_v2/gl3v/xgbtik"
_COUNTER = itertools.count()
COLS = ["f0", "f1", "f2"]
GRID = [{"max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.7, "min_child_weight": 5.0,
         "reg_alpha": 0.1, "reg_lambda": 1.0},
        {"max_depth": 4, "learning_rate": 0.09, "subsample": 0.9, "colsample_bytree": 0.6, "min_child_weight": 8.0,
         "reg_alpha": 0.5, "reg_lambda": 2.0}]
TEST_NS = (2, 4)


def mutant(tmp_path: Path, fname: str, old: str, new: str):
    """Копия пакета с одной заменой; возвращает пакет `xgbtik_mut_N` (модули — атрибутами после import_module)."""
    name = f"xgbtik_mut_{next(_COUNTER)}"
    dst = tmp_path / name
    shutil.copytree(PKG, dst, ignore=shutil.ignore_patterns("__pycache__"))
    f = dst / fname
    src = f.read_text()
    if old not in src:
        pytest.fail(f"фрагмент мутации не найден в {fname}: {old!r}")
    f.write_text(src.replace(old, new, 1))
    sys.path.insert(0, str(tmp_path))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(tmp_path))


def mod(pkg, name: str):
    return importlib.import_module(f"{pkg.__name__}.{name}")


def panel(tickers=("AAA", "BBB", "CCC"), start="2014-06-09", end="2020-12-31", seed=1, sd=0.3) -> pd.DataFrame:
    """Панель как снимок: date, ticker, f0..f2, y1/y5/y22 (RV дня t+h), tp{h}; ln RV = AR(1) + шум, f0 = ln RV дня t."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    parts = []
    for k, t in enumerate(tickers):
        z = np.zeros(len(dates))
        for i in range(1, len(dates)):
            z[i] = 0.8 * z[i - 1] + rng.normal(0, sd)
        parts.append(pd.DataFrame({"date": dates, "ticker": t, "rv": np.exp(z + 0.5 * k), "f0": z + 0.5 * k,
                                   "f1": rng.normal(size=len(dates)), "f2": rng.normal(size=len(dates))}))
    df = pd.concat(parts, ignore_index=True)
    by = df.groupby("ticker", sort=False)
    for h in (1, 5, 22):
        df[f"y{h}"] = by["rv"].shift(-h)
        df[f"tp{h}"] = by["date"].shift(-h)
    return df.drop(columns="rv")


def run(pkg_cell, df, ticker="BBB", stage="T1", h=5, year=2018, grid=GRID):
    return pkg_cell.run_cell(df, stage, ticker, h, year, COLS, grid, n_jobs=1, _test_ns=TEST_NS)
