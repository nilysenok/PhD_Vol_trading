"""Синтетика для тестов листа Р5-C7R (счёт цикла 7: `t4c7/run_unit.py`, `perm.py`, `run.py`): контекст `ctx` без чтения данных диска. По умолчанию 17 бумаг (боевой строгий М17)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import t4c7_e_synth as H
from models_v2.gl3v.t4c7 import ladder as LD

WIDTH = {h: sum(w for _, w in LD.BLOCKS[h]) for h in LD.HS}


def ctx(h: int = 1, n: int = 1500, nt: int = 17, w: float = 0.4, th=(0.4, -0.3, 0.2), amp: float = 0.0, seed: int = 5, lc: float = 0.1, shape: float = 40.0) -> dict:
    """Контекст как у `run_in.load`: key (date, ticker, y, tp), rows, f0, b0, c1k, fr (столбец lc). Истина: w·ℓ + θ·x (до S); даты — с 2017-01-01."""
    keep, H.A = H.A, np.linspace(-0.4, 0.4, nt)
    try:
        rows, _ = H.panel(nt=nt, n=n, h=h, w=w, th=th, amp=amp, seed=seed, d0="2017-01-01", extra_x=WIDTH[h], shape=shape)
    finally:
        H.A = keep
    names = np.array([f"T{i:02d}" for i in range(nt)])
    key = pd.DataFrame({"date": pd.to_datetime(rows.d), "ticker": names[rows.tk], "y": rows.y, "tp": pd.to_datetime(rows.tp)})
    order = key.sort_values(["date", "ticker"], kind="stable").index.to_numpy()
    rows, key = rows.take(order), key.iloc[order].reset_index(drop=True)
    f0 = rows.base_ln.copy()
    return dict(h=h, scope="dev", key=key, rows=rows, f0=f0, b0=f0 + 0.02, c1k=f0 + 0.03, fr=pd.DataFrame({"lc": np.full(len(f0), lc)}), n_rows=len(key))
