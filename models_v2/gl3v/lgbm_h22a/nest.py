"""Проверки вложения и сохранения рыночной части (G3, G7): w = 0, κ = 0 дают входной ряд побитно; среднее ln F по бумагам даты не меняется."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_h22a.stages import Ctx


def mean_ln_by_date(C: Ctx, f: np.ndarray) -> np.ndarray:
    return np.bincount(C.dt.codes, weights=np.log(f), minlength=C.dt.k) / np.bincount(C.dt.codes, minlength=C.dt.k)


def market_drift(C: Ctx, f: np.ndarray, out: np.ndarray) -> float:
    """max по датам |среднее ln out − среднее ln f|."""
    return float(np.abs(mean_ln_by_date(C, out) - mean_ln_by_date(C, f)).max())


def nesting(C: Ctx, S: dict) -> dict:
    """Максимумы |Δ|: w = 0 и κ = 0 против входа (должны быть 0); строки до MINP закрытых пар у PIT-рядов (0);
    дрейф рыночной части у среза с PIT-w, w = 0,5 и w = 1 (≤ 1e-12)."""
    D, early = C.D, C.pr.n < Ly.MINP
    r = {"w0_floor0": 0.0, "pit_early": 0.0, "market": 0.0}
    for name, col in (("F3", "f3"), ("N42", "n42"), ("N43", "n43"), ("N44", "n44"), ("MON", "mon"), ("S10", "s10")):
        f = D[col].to_numpy()
        r["w0_floor0"] = max(r["w0_floor0"], float(np.abs(Ly.xs(f, C.la, 0.0, C.dt) - f).max()), float(np.abs(Ly.floor(f, 0.0, C.g) - f).max()))
        for k in ("S1", "S2", "S3"):
            r["pit_early"] = max(r["pit_early"], float(np.abs(S[f"{name}.{k}"][early] - f[early]).max()))
        for out in (S[f"{name}.S2"], Ly.xs(f, C.la, 0.5, C.dt), Ly.xs(f, C.la, 1.0, C.dt)):
            r["market"] = max(r["market"], market_drift(C, f, out))
    r["early_rows"] = int(early.sum())
    return r
