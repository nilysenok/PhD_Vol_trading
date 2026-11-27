"""Загрузка сохранённых рядов с t⁺ и применение калибровки без переобучения (ряды `common/m17_series.py`, t⁺ — `data.load('full')`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import data
from ..common.m17 import N_TICKERS
from ..common.m17_series import series
from . import pit, spec

_PANEL: dict = {}


class TickerRefusal(Exception):
    """Ряд не содержит ровно 17 бумаг."""


def _tp_table() -> pd.DataFrame:
    if "p" not in _PANEL:
        P = data.load("full")
        _PANEL["p"] = P[["date", "ticker"] + [f"{a}{h}" for h in data.HORIZONS for a in ("y", "tp")]]
    return _PANEL["p"]


def load_frames(key: str, h: int) -> list:
    """Кадры (по зёрнам) ряда `key` на горизонте h со столбцом tp; факт ряда обязан совпасть с y{h} панели; бумаг ровно 17."""
    s = next(x for x in series() if x.key == key)
    frames, _ = s.load(h)
    P = _tp_table()[["date", "ticker", f"y{h}", f"tp{h}"]]
    out = []
    for d in frames:
        m = d.merge(P, on=["date", "ticker"], how="left")
        if m[f"tp{h}"].isna().any() or not np.allclose(m["rv"], m[f"y{h}"], rtol=1e-9):
            raise ValueError(f"{key} h={h}: t⁺ не найдено или факт не совпал с панелью")
        if m["ticker"].nunique() != N_TICKERS:
            raise TickerRefusal(f"{key} h={h}: бумаг {m['ticker'].nunique()} из {N_TICKERS}")
        out.append(m.rename(columns={f"tp{h}": "tp"})[["date", "ticker", "rv", "f", "tp"]])
    return out


def calibrate(df: pd.DataFrame, variant: str, c: spec.Cell, pools: list | None = None) -> pd.DataFrame:
    """Кадр с f·c; отказ, если поправка уже включена в ряд ячейки, ряд уже калиброван или вариант ячейке не разрешён."""
    if c.included or df.attrs.get("kal"):
        raise spec.AlreadyCalibrated(f"{c.model} h={c.h}: поправка уже включена или ряд уже калиброван ({df.attrs.get('kal')})")
    if variant not in c.variants:
        raise ValueError(f"{c.model} h={c.h}: вариант {variant} не разрешён")
    k = pit.factor(df, variant, pools)
    out = df.assign(f=df["f"].to_numpy(float) * k, c=k)
    out.attrs["kal"] = variant
    return out


def calibrate_cell(model: str, h: int, variant: str, raw: dict) -> list:
    """Калиброванные кадры (по зёрнам) ячейки; `raw[(model, h)]` — исходные кадры по зёрнам. КЛ5 — пул трёх горизонтов того же зерна."""
    c = spec.cell(model, h)
    res = []
    for i, df in enumerate(raw[(model, h)]):
        pools = [raw[(model, g)][i] for g in c.pool_hs] if variant == "KL5" else None
        res.append(calibrate(df, variant, c, pools))
    return res


def load_raw(model: str) -> dict:
    """Исходные кадры всех ячеек модели."""
    return {(model, c.h): load_frames(c.key, c.h) for c in spec.cells_of(model)}
