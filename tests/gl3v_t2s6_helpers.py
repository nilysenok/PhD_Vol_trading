"""Общие помощники тестов T2S6 (не тесты): синтетическая панель, спецификация, временный реестр."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t2 import ctx as C
from models_v2.gl3v.t2s6 import calc


def synth(seed: int = 0) -> C.Ctx:
    """Синтетическая панель 2013–2025: 3 бумаги, 100 строк в год на бумагу до 20 декабря, t⁺ = дата + 22 суток (пары декабря закрываются в январе); 8 столбцов HARJ_D0."""
    rng = np.random.default_rng(seed)
    dates = np.concatenate([pd.date_range(f"{y}-01-02", f"{y}-12-20", periods=100).values for y in range(2013, 2026)])
    n = len(dates) * 3
    cx = C.Ctx.__new__(C.Ctx)
    cx.date = np.tile(dates, 3).astype("datetime64[ns]")
    cx.tp = cx.date + np.timedelta64(22, "D")
    cx.year = pd.DatetimeIndex(cx.date).year.to_numpy()
    cx.ticker = np.repeat(np.array(["A", "B", "C"]), len(dates))
    cx.cols = list(data.HARJ_D0)
    cx.X = np.exp(rng.normal(-1, 0.5, size=(n, 8))).astype(np.float32)
    cx.y = np.exp(0.7 * np.log(cx.X[:, 2]) + 0.05 * rng.normal(size=n))
    cx.yc, cx.m0, cx.n, cx.h = cx.y.copy(), cx.X[:, 2].astype(float), n, 22
    return cx


def cfg(**kw) -> calc.Cfg:
    return calc.Cfg(**{**dict(h=22, cols="F1", depth=3, cap=25, fixed=None, refit=2, hp="json", seeds=(42,)), **kw})
