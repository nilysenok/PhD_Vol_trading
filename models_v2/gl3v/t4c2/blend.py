"""Цикл 2 гибрида, ступень P (простое смешивание откалиброванных каналов): геометрический пул ln F = Σ ω_k ln F_k.

Смешивание — только в ln F (не в уровне F). Веса месяца — по закрытым парам: `wf.walk(freq='M')` даёт обучение t⁺ < начала месяца
(«закрыто + 1» запрещено); до MIN_POOL закрытых сессий — равные веса. P1e — равные веса всегда (контроль без обучения весов).
Числовое ядро (`fit_simplex`) — `t4.c1_fit` (проверено в цикле 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import wf
from models_v2.gl3v.t4 import c1_fit as F

MIN_POOL = 126


def mix(L: np.ndarray, w: np.ndarray) -> np.ndarray:
    """ln F = L·w: L — ln прогнозов каналов (n × k), w — веса на симплексе."""
    w = np.asarray(w, float)
    if (w < -1e-12).any() or abs(w.sum() - 1.0) > 1e-9:
        raise ValueError("веса вне симплекса")
    return np.asarray(L, float) @ w


def steps_of(fr: pd.DataFrame) -> list:
    return list(wf.walk(fr, "dev", freq="M"))


def sessions(fr: pd.DataFrame, idx: np.ndarray) -> int:
    return int(fr["date"].iloc[idx].nunique())


def month_weights(y: np.ndarray, L: np.ndarray, n_sessions: int, mode: str) -> np.ndarray:
    """Веса месяца по закрытым парам обучения (y, L); равные — для mode 'equal' и до MIN_POOL сессий."""
    k = L.shape[1]
    if mode == "equal" or n_sessions < MIN_POOL:
        return np.full(k, 1.0 / k)
    return F.fit_simplex(y, L)


def walk_pool(fr: pd.DataFrame, L: np.ndarray, mode: str = "fit", steps: list | None = None) -> tuple:
    """-> (ln F по строкам кадра, журнал месяцев). mode: 'fit' (P1) | 'equal' (P1e)."""
    if mode not in ("fit", "equal"):
        raise ValueError(f"mode {mode!r}")
    y, steps = fr["y"].to_numpy(float), steps or steps_of(fr)
    out, log = np.full(len(fr), np.nan), []
    for st in steps:
        w = month_weights(y[st.train], L[st.train], sessions(fr, st.train), mode)
        out[st.test] = mix(L[st.test], w)
        log.append({"start": str(st.start.date()), "n_train": int(len(st.train)), "w": w.tolist()})
    if not np.isfinite(out).all():
        raise RuntimeError("пул: прогноз не определён на части строк")
    return out, log
