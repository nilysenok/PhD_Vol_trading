"""Лист H22, отступление (а): `h22_boot.dates` (части `boot.wide` + `boot.stationary_indices`) против прямого вызова `stat/boot.boot_m17` и `boot.resample` на том же ряде.

`boot_m17` возвращает p для D̄ и процентили p10 / p90 величины Λ* = 100·(М17_a*/М17_b* − 1). При b ≡ 1 (b = 1 в каждой строке) Λ* = 100·(М17* − 1) —
так М17* выборок восстанавливается из прямого вызова. Сверка: p10, p90, число нечисловых выборок (прямой вызов), все B значений и доля ≥ цели (`resample`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..stat import boot
from . import h22_boot as B
from . import h22_core as C
from . import h22_data as D


def compare(L: pd.DataFrame) -> pd.DataFrame:
    """P4_SVERKA_BOOT: основная схема П4 (блок 44, B = 9999, seed 2811) тремя путями; в Λ* — значения в процентах от М17* = 1 + Λ*/100."""
    x = B.dates(L, B.BLOCK_MAIN)
    lam = 100.0 * (x - 1.0)
    Lb = L.assign(b=1.0)
    direct = boot.boot_m17(Lb, D.H, B.B_MAIN, B.SEED)
    parts = np.concatenate([la for _, la in boot.resample(Lb, D.H, B.B_MAIN, B.SEED)])
    ok, okp = np.isfinite(lam), np.isfinite(parts)
    both = ok & okp
    rows = [("lam_p10, %", direct["lam_p10"], float(np.percentile(lam[ok], 10)), "boot_m17 (прямой вызов)"),
            ("lam_p90, %", direct["lam_p90"], float(np.percentile(lam[ok], 90)), "boot_m17 (прямой вызов)"),
            ("n_invalid", float(direct["n_invalid"]), float((~ok).sum()), "boot_m17 (прямой вызов)"),
            ("max |Λ*(resample) − 100·(М17* − 1)| по выборкам (ожидание 0)", 0.0, float(np.abs(parts[both] - lam[both]).max()), "boot.resample (генератор внутри boot_m17)"),
            ("выборок с разной нечисловостью (ожидание 0)", 0.0, float((ok != okp).sum()), "boot.resample"),
            ("доля М17* ≥ 1,100", B.share_ge(1.0 + parts / 100.0, C.GOAL), B.share_ge(x, C.GOAL), "boot.resample, М17* = 1 + Λ*/100")]
    return pd.DataFrame([{"item": i, "reference": a, "h22_dates": b, "diff": b - a, "reference_source": s} for i, a, b, s in rows])
