"""C8 диагностика 0 (arhitektor, Р6-ARH8): структура сохранённых единиц C7/C5 — только чтение, ничего не пишет.

Запуск: python3 docs/otchety/gl3v/T4/C8/diag/d0_struct.py
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[6]
T4 = ROOT / "data/regen/gl3v/T4"


def show(obj, pre="", depth=0):
    if depth > 2:
        return
    if isinstance(obj, dict):
        for k, v in list(obj.items())[:60]:
            desc = type(v).__name__
            if isinstance(v, np.ndarray):
                desc += f" {v.shape} {v.dtype}"
            elif hasattr(v, "shape"):
                desc += f" {v.shape}"
            elif isinstance(v, (list, tuple)):
                desc += f" len={len(v)}"
            elif isinstance(v, (int, float, str)):
                desc += f" = {str(v)[:60]}"
            print(f"{pre}{k!s}: {desc}")
            if isinstance(v, dict):
                show(v, pre + "  ", depth + 1)
    else:
        print(pre, type(obj).__name__)


for name in sys.argv[1:] or ["T4C7H1.unit_h1_O.pkl", "T4C5H1.unit_h1_O.pkl"]:
    print("=====", name)
    with open(T4 / name, "rb") as f:
        show(pickle.load(f))
