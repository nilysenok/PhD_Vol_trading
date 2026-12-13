"""Помощники тестов счёта цикла 5 (Р5-T4C5R): синтетические контексты `run_in.load` для h1/h5/h22 (только синтетика; реальных данных и реестра нет)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import wf
from models_v2.gl3v.t4c5 import h1syn, h22_syn, run_in as RI


def _ctx(h: int, fr: pd.DataFrame, lf: np.ndarray, err=None) -> dict:
    key = fr[["date", "ticker", "tp", "y"]].reset_index(drop=True)
    RI.check_scope(key, "dev")
    steps = list(wf.walk(key, "dev", freq="M"))
    b0 = np.asarray(lf, float)
    return dict(h=h, scope="dev", key=key, steps=steps, b0=b0, b0_name=RI.B0_CH[h], comp={"H": b0, "X": b0, "L": b0}, c1k=b0 - 0.3, calibrated=h == 5, err=err)


def ctx_h1(signal: bool = True, n_days: int = 900, seed: int = 11, n_tick: int = 14) -> dict:
    fr = h1syn.make_panel(n_days=n_days, n_tick=n_tick, seed=seed, signal=signal)
    return _ctx(1, fr, fr["lf"].to_numpy(float))


def ctx_h5(signal: bool = True, n_days: int = 900, seed: int = 11, n_tick: int = 14) -> dict:
    fr1 = h1syn.make_panel(n_days=n_days, n_tick=n_tick, seed=seed, signal=signal)
    fr5 = h1syn.to_h5(fr1)
    return _ctx(5, fr5, fr5["lf"].to_numpy(float), err=RI.frame(fr1, fr1["lf"].to_numpy(float)))


def ctx_h22(kind: str = "info", n_days: int = 900, n_t: int = 17, seed: int = 3) -> dict:
    """kind: info — динамика F⁰ точна (nz = 0: сжатие не нужно), noise — динамика ≡ шум (β = 0: Z1 ≈ Z1t), mid — динамика наполовину информативна (β ≈ ½: Z1 лучше базы и Z1t),
    mkt — рынок в y (mamp)."""
    kw = dict(info=dict(dyn=1.0, nz=0.0), noise=dict(dyn=0.0, nz=0.5), mid=dict(dyn=1.0, nz=1.0), mkt=dict(dyn=0.0, nz=0.3, mamp=0.6))[kind]
    fr, lf = h22_syn.world(n_days=n_days, n_t=n_t, seed=seed, **kw)
    return _ctx(22, fr, lf)
