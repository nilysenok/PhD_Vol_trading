"""Спецификация конфигурации T2 (карточка C1 разд. 3) и её sha; H0 (X4a) и куб LHS (X4b)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

HORIZONS = (1, 5, 22)
SEEDS = (42, 43, 44)
H0 = {"max_depth": 6, "learning_rate": 0.04, "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 20,
      "reg_alpha": 0.1, "reg_lambda": 1.0, "gamma": 0.0}


@dataclass(frozen=True)
class Spec:
    """feat: 'x0' (diss + медиана + NaN/inf→0, матрица X0) | 'mix' (23 собств. + 211 PIT, NaN родные);
    split: 'diss' (год t < Y−1, ES на годе Y−1, без очистки, без дообучения) | 'p1' (блок Y−1: обучение t⁺ ≤ 31.12.(Y−2),
    валидация Y−1 с t⁺ ≤ 31.12.(Y−1), без дообучения) | 'p0' (ES как p1, затем дообучение на t⁺ ≤ 31.12.(Y−1));
    hp: 'json' | 'h0' | 'x4b' (таблица hp_ref); trees: 'es_json' (потолок json) | 'es1000' | 'blk_med' | 'blk_arg';
    target: 'abs' ln RV_{t+h} | 'rel' ln RV_{t+h} − ln rv_m0 | 'avg' ln среднего RV [t+1, t+h]; level: S0…S4."""
    feat: str = "mix"
    extra: bool = False
    cols8: bool = False
    split: str = "diss"
    hp: str = "json"
    hp_ref: str = ""
    trees: str = "es_json"
    target: str = "abs"
    level: str = "S0"

    def d(self) -> dict:
        return asdict(self)

    def sha(self, **more) -> str:
        return hashlib.sha256(json.dumps({**self.d(), **more}, sort_keys=True).encode()).hexdigest()


def sha_of(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


RANGES = (("max_depth", "int", 3, 8), ("learning_rate", "log", 0.02, 0.10), ("subsample", "lin", 0.5, 1.0),
          ("colsample_bytree", "lin", 0.4, 0.9), ("min_child_weight", "log", 1.0, 60.0),
          ("reg_alpha", "log", 1e-3, 5.0), ("reg_lambda", "log", 1e-2, 10.0))


def lhs_cube(seed: int = 42, n: int = 40) -> list:
    """Куб LHS-n (scipy qmc.LatinHypercube, d=7, фиксированный seed) в диапазонах карточки 3.1 (X4b)."""
    from scipy.stats import qmc
    u = qmc.LatinHypercube(d=len(RANGES), seed=seed).random(n)
    pts = []
    for row in u:
        p = {"gamma": 0.0}
        for (name, kind, lo, hi), x in zip(RANGES, row):
            if kind == "int":
                p[name] = int(min(hi, lo + np.floor(x * (hi - lo + 1))))
            elif kind == "log":
                p[name] = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo))))
            else:
                p[name] = float(lo + x * (hi - lo))
        pts.append(p)
    return pts
