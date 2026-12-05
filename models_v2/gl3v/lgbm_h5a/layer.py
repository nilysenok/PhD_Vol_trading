"""Ступень «срез» H5-7 над калиброванным рядом GF175 (карточка `H5-7.md`): чистые функции над кадрами, файлов не читают.

ln G = M_d + (1 − w)·(ln F − M_d) + w·(ln m252 − A_d): M_d — среднее ln F по бумагам даты, A_d — среднее ln m252 (`lgbm_h22a.layers.xs`).
m252 — среднее RV бумаги за 252 сессии по день d включительно (не меньше 126 наблюдений). w — один на дату: минимум суммы QLIKE закрытых пар (t⁺ ≤ d) по сетке
0; 0,125; …; 1 (ничья — меньшее; меньше 60 закрытых пар — 0). Строки с RV ≤ 0 в сумму пар не входят (QLIKE не определён), в кадре остаются.
Замороженный протокол теста 2019: даты строк обрезаны сверху D_STAR (`lgbm_t19.calib.frozen_pairs`) — строка 2019 года видит ровно пары t⁺ ≤ 2018-12-31.
Закрытие пар и якорь вынесены в `make_pairs` / `anchor_m252`, чтобы тесты подменяли их мутантами (режимов «как было с ошибкой» в коде нет).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.lgbm_h22a import anchors as A
from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_h5a import spec
from models_v2.gl3v.lgbm_t19 import calib

GRID = Ly.GW  # 0; 0,125; …; 1 — сетка карточки H5-7 (без подбора)


def anchor_m252(panel: pd.DataFrame) -> pd.DataFrame:
    """date, ticker, m252 по сессиям СВОЕЙ бумаги; окно заканчивается строкой d (в панели нет дат позже границы окна)."""
    Q = panel[["date", "ticker", "rv"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    return A.roll_anchors(Q, spec.WIN_M).rename(columns={"am": "m252"})[["date", "ticker", "m252"]]


def attach(frame: pd.DataFrame, anchors: pd.DataFrame) -> pd.DataFrame:
    """Кадр + якорь дня d (порядок строк кадра сохраняется)."""
    out = frame.merge(anchors, on=["date", "ticker"], how="left", validate="one_to_one")
    if not ((out["date"].to_numpy() == frame["date"].to_numpy()).all() and (out["ticker"].to_numpy() == frame["ticker"].to_numpy()).all()):
        raise ValueError("слияние с якорем изменило порядок строк")
    return out


def make_pairs(date: np.ndarray, tp: np.ndarray, y: np.ndarray, frozen: bool) -> Ly.Pairs:
    """Закрытые пары: строка даты d видит пары с t⁺ ≤ d (frozen — только t⁺ ≤ D_STAR)."""
    return calib.frozen_pairs(date, tp, y) if frozen else Ly.Pairs(date, tp, y)


def _ln(x) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.asarray(x, float))


def slice_stage(frame: pd.DataFrame, grid=GRID, frozen: bool = False) -> tuple:
    """(G, w, закрытых пар) для кадра со столбцами date, ticker, rv, tp, F, m252; строки кадра — как есть (порядок влияет на ничьи суммирования)."""
    d = frame["date"].to_numpy("datetime64[ns]")
    tp = pd.to_datetime(frame["tp"]).to_numpy("datetime64[ns]")
    y, F, la = frame["rv"].to_numpy(float), frame["F"].to_numpy(float), _ln(frame["m252"])
    ok = np.isfinite(y) & (y > 0)
    pr = make_pairs(d, tp, y, frozen)
    n, y1, dt = pr.csum(ok.astype(float)), np.where(ok, y, 1.0), Ly.Dates(d)
    C = np.column_stack([pr.csum(np.where(ok, evalq.qlike(y1, Ly.xs(F, la, v, dt)), 0.0)) for v in grid])
    w = np.where(n >= Ly.MINP, np.asarray(grid, float)[np.argmin(C, axis=1)], 0.0)
    return Ly.xs(F, la, w, dt), w, n
