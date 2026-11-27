"""Цикл 2 гибрида: кадр ступеней = кадр каналов `chan.frame` (+ шкала С) + состояния M10 цикла 1 (склад r2, бары < 2022) + ln RV дня d.

Столбцы состояний: e (X1), xW, xWs, xWp (W1), xD, xDr (D1); `ln_rv0` — ln RV дня d своей шкалы (шкала О — панель L0 `rv_d0`, шкала С — `rvc` дня d);
`rvc` — для терциля G1. Все — данные ≤ закрытия d (PIT; сам склад — код цикла 1, `c1_m10`). Строки без состояний (e) получают 0, как в цикле 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t4 import c1_data as D, c1_m10 as M

STATE_COLS = ["e", "xW", "xWs", "xWp", "xD", "xDr"]


def with_states(fr: pd.DataFrame, scale: str, m10: pd.DataFrame, pan: pd.DataFrame | None = None) -> pd.DataFrame:
    """Кадр цикла 2 на шкале `scale` ('O' | 'C'). Шкала С — цель RV основной сессии дня t⁺ (`D.to_scale_c`), как в цикле 1."""
    if scale not in ("O", "C"):
        raise ValueError(f"шкала {scale!r}")
    if scale == "C":
        fr = D.to_scale_c(fr, M.rvc_map(m10))
    out = fr.merge(m10[["date", "ticker", *STATE_COLS, "rvc"]], on=["date", "ticker"], how="left")
    out["e"] = out["e"].fillna(0).astype(int)
    if scale == "C":
        out["ln_rv0"] = np.log(out["rvc"].to_numpy(float))
    else:
        pan = data.load("dev") if pan is None else pan
        out = out.merge(pan[["date", "ticker", "rv_d0"]], on=["date", "ticker"], how="left")
        out["ln_rv0"] = np.log(out["rv_d0"].to_numpy(float))
    if len(out) != len(fr):
        raise RuntimeError("кадр цикла 2: слияние изменило число строк")
    return out
