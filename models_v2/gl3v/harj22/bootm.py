"""М2: блочный бутстрап М17 по датам существующим инструментом `stat.boot.resample` (без правки кода).

Единица — дата целиком (все 17 бумаг даты вместе), стационарный Политис–Романо, циркулярно, средний блок `mean_block(h)`.
Таблица потерь: a = потеря N1, b ≡ 1, тогда М17* = 1 + Λ*/100, где Λ* — выход `resample` (карточка §3, М2). Центровки нет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..stat import boot as sboot
from . import spec


def _pair(L: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"date": L["date"].to_numpy(), "ticker": L["ticker"].to_numpy(), "a": L["a"].to_numpy(float), "b": 1.0})


def m17_star(L: pd.DataFrame, h: int, B: int, seed: int, resample_fn=None) -> np.ndarray:
    """Величины М17* по B выборкам (NaN — выборка, где у бумаги нет строк). `resample_fn` — только для мутантов теста."""
    fn = sboot.resample if resample_fn is None else resample_fn
    with np.errstate(all="ignore"):  # ложные флаги FP в matmul (macOS Accelerate); невалидные выборки видны как NaN и считаются в `summary`
        return np.concatenate([1.0 + la / 100.0 for _, la in fn(_pair(L), h, B, seed)])


def unit_identity(L: pd.DataFrame) -> float:
    """М2 (i): тождество единичной выборки на тех же матрицах `wide`: вес 1 на каждую дату → М17 (b ≡ 1 даёт знаменатель 1)."""
    A, Bm, P, _ = sboot.wide(_pair(L))
    W = np.ones(A.shape[0])
    with np.errstate(all="ignore"):
        qa, qb = (W @ A) / (W @ P), (W @ Bm) / (W @ P)
    return float(1.0 + 100.0 * (qa.mean() / qb.mean() - 1.0) / 100.0)


def summary(x: np.ndarray, point: float) -> dict:
    """Доля выборок с М17* ≤ цели, процентили (2,5 / 10 / 50 / 90 / 97,5 — «как есть», без центровки), смещение, число невалидных."""
    ok = np.isfinite(x)
    v = x[ok]
    p = {k: float(np.percentile(v, k)) for k in (2.5, 10, 50, 90, 97.5)}
    return {"B": int(len(x)), "n_invalid": int((~ok).sum()), "share_le": float(np.mean(v <= spec.GOAL)), "p2_5": p[2.5], "p10": p[10], "p50": p[50],
            "p90": p[90], "p97_5": p[97.5], "bias": float(v.mean() - point), "sd": float(v.std(ddof=1))}


def run_all(L: pd.DataFrame, point: float) -> list:
    """Строки таблицы: основной (блок 44, seed 2811, B 9999); блоки 22 и 88; seeds 2812 и 2813; B = 2000 (как в UPR8)."""
    jobs = [("основной", spec.BLOCK_MAIN, spec.SEED, spec.B_MAIN), ("блок 22", 22, spec.SEED, spec.B_MAIN), ("блок 88", 88, spec.SEED, spec.B_MAIN)]
    jobs += [(f"seed {s}", spec.BLOCK_MAIN, s, spec.B_MAIN) for s in spec.SEEDS[1:]] + [("B = 2000", spec.BLOCK_MAIN, spec.SEED, spec.B_NI)]
    rows = []
    for lab, block, seed, B in jobs:
        s = summary(m17_star(L, spec.BLOCK_H[block], B, seed), point)
        rows.append({"label": lab, "block": block, "seed": seed, **s})
    return rows


def case_of(main: dict) -> str:
    """Исход §4 карточки по положению цели в [p10; p90] величины М17*: П1 — p90 ≤ цели; П3 — p10 > цели; иначе П2 (цель внутри)."""
    if main["p90"] <= spec.GOAL:
        return "П1"
    if main["p10"] > spec.GOAL:
        return "П3"
    return "П2"
