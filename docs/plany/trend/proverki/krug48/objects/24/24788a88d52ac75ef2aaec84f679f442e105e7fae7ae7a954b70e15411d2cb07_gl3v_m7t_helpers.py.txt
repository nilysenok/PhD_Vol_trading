"""Общее для тестов Р3-M7T (`test_gl3v_m7t_*.py`): мутант-копия модуля `m7z` в каталоге scratchpad и синтетические бары 10 минут.

Мутант — копия исходника с одной подложенной заменой (`old` → `new`); замена обязана найтись, иначе тест не доказывает ничего.
Копия лежит в `MUT_DIR` и грузится как подмодуль пакета `models_v2.gl3v.m7z` (относительные импорты работают).
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MUT_DIR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3M7T2")
PKG = "models_v2.gl3v.m7z"
ROOT = Path(__file__).resolve().parents[1]


def mutant(mod: str, old: str, new: str, pkg: str = PKG):
    """Копия `<pkg>/<mod>.py` (по умолчанию `m7z`) с заменой `old` → `new` (ровно одно вхождение у `old`), загруженная как модуль."""
    src = (ROOT / pkg.replace(".", "/") / f"{mod}.py").read_text(encoding="utf-8")
    assert src.count(old) == 1, f"{mod}: подложить мутацию нельзя, вхождений {src.count(old)}: {old!r}"
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha1((old + new).encode()).hexdigest()[:8]
    p = MUT_DIR / f"{mod}__{tag}.py"
    p.write_text(src.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"{pkg}.{mod}__{tag}", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m              # dataclass и подобное ищут модуль по имени; имя уникально (хэш мутации)
    spec.loader.exec_module(m)
    return m


CAUGHT = (AssertionError, ValueError, SystemExit, pytest.fail.Exception)   # любой способ, которым тест отвергает мутанта


def real(mod: str):
    return importlib.import_module(f"{PKG}.{mod}")


SLOTS = ["10:10", "10:20", "10:30", "10:40"]
SEAS = {"G": 2.0, "10:10": 1.0, "10:20": 0.5, "10:30": 0.5, "10:40": 1.5}


def bars(seed: int = 11, y0: str = "2014-06-02", years: int = 6) -> pd.DataFrame:
    """Синтетические бары: GJR-процесс в б.п., слот G первым в дате, известная сезонность слотов."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(y0, periods=250 * years)
    rows, s2 = [], 15.0 ** 2
    for d in days:
        for sl in ["G"] + SLOTS:
            x = np.sqrt(s2 * SEAS[sl]) * rng.standard_normal()
            rows.append((d, sl, x))
            s2 = 6.0 + (0.06 + 0.08 * (x < 0)) * x ** 2 / SEAS[sl] + 0.85 * s2
    return pd.DataFrame(rows, columns=["date", "slot", "r"])


def corrupt_after(b: pd.DataFrame, t0: pd.Timestamp) -> pd.DataFrame:
    """Порча баров строго после даты t0 (масштаб и слот-специфичная правка)."""
    r = b["r"].to_numpy().copy()
    late = (b["date"] > t0).to_numpy()
    r[late] *= 1.7
    r[late & (b["slot"] == "10:20").to_numpy()] *= 3.0
    return b.assign(r=r)
