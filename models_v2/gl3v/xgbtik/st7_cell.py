"""Ячейки ступеней Т13 (опора — линейная HAR своей бумаги): T13_0, T13_а / T13_5а (своя настройка), T6_13_а, T12_13_а (общий выбор).

Как `st4_cell`, но base_margin = прогноз МНК-регрессии своей бумаги (`st7_har`), оценённой ТОЛЬКО на обучающих строках той модели, что прогнозирует:
настройка и s²-вал — на строках tune_train (без валидационного года), итоговая модель — на final_train (все строки п. 0.4); для строк валидации и
прогнозного года коэффициенты те же, что у их модели. base_score = 0, ŷ = опора + деревья. Каждая ячейка возвращает и остатки валидационного
года (модель без него) — файл `ostatki/` для формы Т2в. Замена опоры при x ≤ 0 / пропуске — среднее ln RV обучающей части модели.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from models_v2.gl3v.common import data

from . import cell, store, windows
from .consts import CELLS, EPS, FIXED, NS
from .grid import check_params
from .st2_cell import load_curves, pick_common
from .st6_ostatki import residuals
from .st6_pick import pick_multi
from .st7_har import fit, predict
from .st7_stages import ST7, cols_of


def _dm(df: pd.DataFrame, cols: list, y: np.ndarray | None = None, bm: np.ndarray | None = None) -> xgb.DMatrix:
    return xgb.DMatrix(df[cols].to_numpy(dtype=np.float32), label=y, base_margin=bm, missing=np.nan)


def _mk(df: pd.DataFrame, mask: np.ndarray, cols: list, bm, y: np.ndarray | None = None) -> xgb.DMatrix:
    return _dm(df[mask], cols, None if y is None else y[mask], bm(mask))


def _train(point: dict, dtr: xgb.DMatrix, rounds: int, n_jobs: int) -> xgb.Booster:
    return xgb.train({**FIXED, **point, "max_depth": int(point["max_depth"]), "base_score": 0.0, "nthread": n_jobs}, dtr,
                     num_boost_round=rounds)


def _base(df: pd.DataFrame, y: np.ndarray, fit_mask: np.ndarray) -> tuple:
    """(опора строк по маске, коэффициенты, fallback): регрессия оценена на строках fit_mask."""
    coef, fb = fit(df, y, fit_mask), float(np.mean(y[fit_mask]))
    return (lambda mask: predict(df[mask], coef, fb)), coef, fb


def _prep(panel: pd.DataFrame, ticker: str, h: int, year: int, all_cols: list):
    cols = cols_of(all_cols)
    df = panel[panel["ticker"] == ticker]
    df = df[df[f"y{h}"].notna()].reset_index(drop=True)
    rv = df[f"y{h}"].to_numpy(dtype=float)
    y = np.log(rv + EPS)
    m = windows.split(df["date"], df[f"tp{h}"], year, None)
    if not all(m[k].any() for k in ("tune_train", "tune_val", "final_train", "test")):
        raise ValueError(f"пустое окно: {ticker} h{h} Y{year}")
    return cols, df, rv, y, m


def _frame(df, te, h, rv, y, yhat, s2_tr, s2_val) -> pd.DataFrame:
    out = df.loc[te, ["ticker", "date", f"tp{h}"]].rename(columns={f"tp{h}": "tdate"}).reset_index(drop=True)
    out["rv"], out["y"], out["yhat"] = rv[te], y[te], yhat
    out["s2_tr"], out["s2_val"] = s2_tr, s2_val
    return out


def _meta(stage, ticker, h, year, m, bases, s2_tr, s2_val, t0, n_jobs, **extra) -> dict:
    """bases = ((коэф., fallback) настройки, (коэф., fallback) итога)."""
    (ct, ft), (cf, ff) = bases
    return {"stage": stage, "ticker": ticker, "h": h, "year": year, "n_train_tune": int(m["tune_train"].sum()),
            "n_val": int(m["tune_val"].sum()), "n_train_final": int(m["final_train"].sum()), "n_test": int(m["test"].sum()),
            "s2_tr": s2_tr, "s2_val": s2_val, "har_tune": None if ct is None else [float(c) for c in ct], "fallback_tune": ft,
            "har_final": None if cf is None else [float(c) for c in cf], "fallback_final": ff, "n_jobs": n_jobs,
            "seconds": round(time.time() - t0, 2), **extra}


def _final(df, cols, rv, y, fin, te, bfin, p, n, n_jobs):
    """Итоговая модель на final_train с опорой bfin: (прогноз года Y, s²-обуч)."""
    bst = _train(p, _mk(df, fin, cols, bfin, y), n, n_jobs)
    s2_tr = cell._var(rv[fin], y[fin], bst.predict(_mk(df, fin, cols, bfin), iteration_range=(0, n)))
    yhat = bst.predict(_mk(df, te, cols, bfin), iteration_range=(0, n))
    return yhat, s2_tr


def zero_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, n_jobs: int = 1):
    """T13_0: ŷ = опора (итоговая регрессия на final_train); s²-обуч — остатки опоры на final_train, s²-вал — остатки регрессии настройки на валидации."""
    t0 = time.time()
    cols, df, rv, y, m = _prep(panel, ticker, h, year, all_cols)
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    btr, c_tr, f_tr = _base(df, y, tr)
    bfin, c_fin, f_fin = _base(df, y, fin)
    yv, yhat = btr(va), bfin(te)
    s2_tr, s2_val = cell._var(rv[fin], y[fin], bfin(fin)), cell._var(rv[va], y[va], yv)
    meta = _meta(stage, ticker, h, year, m, ((c_tr, f_tr), (c_fin, f_fin)), s2_tr, s2_val, t0, n_jobs, n_features=len(cols), point=None, n_estimators=0,
                 params=None, qlike_val_best=cell._qlike(rv[va], yv))
    return _frame(df, te, h, rv, y, yhat, s2_tr, s2_val), meta, residuals(df, h, va, yv, rv, y)


def tune_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, _test_ns=None):
    """Своя настройка по п. 0.6 с опорой: кривая валидации по n ∈ NS (опора валидации — регрессия на tune_train), итоговая модель."""
    t0 = time.time()
    ns = NS if _test_ns is None else _test_ns
    for p in grid:
        check_params(p)
    if _test_ns is None:
        for n in ns:
            check_params(grid[0], n)
    cols, df, rv, y, m = _prep(panel, ticker, h, year, all_cols)
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    btr, c_tr, f_tr = _base(df, y, tr)
    bfin, c_fin, f_fin = _base(df, y, fin)
    dtr, dva = _mk(df, tr, cols, btr, y), _mk(df, va, cols, btr)
    curve, val_hat = [], {}
    for i, p in enumerate(grid):
        bst = _train(p, dtr, max(ns), n_jobs)
        for n in ns:
            val_hat[(i, n)] = bst.predict(dva, iteration_range=(0, n))
            curve.append((i, n, cell._qlike(rv[va], val_hat[(i, n)])))
    bi, bn, bq = min(curve, key=lambda r: (r[2], r[0], r[1]))
    check_params(grid[bi], None if _test_ns else bn)
    yhat, s2_tr = _final(df, cols, rv, y, fin, te, bfin, grid[bi], bn, n_jobs)
    yv = val_hat[(bi, bn)]
    s2_val = cell._var(rv[va], y[va], yv)
    meta = _meta(stage, ticker, h, year, m, ((c_tr, f_tr), (c_fin, f_fin)), s2_tr, s2_val, t0, n_jobs, n_features=len(cols), point=bi, n_estimators=bn,
                 params=grid[bi], qlike_val_best=bq, qlike_val=[[int(i), int(n), q] for i, n, q in curve])
    return _frame(df, te, h, rv, y, yhat, s2_tr, s2_val), meta, residuals(df, h, va, yv, rv, y)


def final_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, pt: int, n: int, n_jobs: int = 1,
               _test: bool = False):
    """Итоговая модель бумаги в заданной точке (pt, n); s²-вал и остатки — модель настройки (без года Y−1) с той же точкой и опорой по tune_train."""
    t0 = time.time()
    check_params(grid[pt], None if _test else n)
    cols, df, rv, y, m = _prep(panel, ticker, h, year, all_cols)
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    btr, c_tr, f_tr = _base(df, y, tr)
    bfin, c_fin, f_fin = _base(df, y, fin)
    yhat, s2_tr = _final(df, cols, rv, y, fin, te, bfin, grid[pt], n, n_jobs)
    bv = _train(grid[pt], _mk(df, tr, cols, btr, y), n, n_jobs)  # модель без валидационного года
    yv = bv.predict(_mk(df, va, cols, btr), iteration_range=(0, n))
    s2_val = cell._var(rv[va], y[va], yv)
    meta = _meta(stage, ticker, h, year, m, ((c_tr, f_tr), (c_fin, f_fin)), s2_tr, s2_val, t0, n_jobs, n_features=len(cols), point=pt, n_estimators=n,
                 params=grid[pt], common=True, source=ST7[stage][2], qlike_val_best=cell._qlike(rv[va], yv))
    return _frame(df, te, h, rv, y, yhat, s2_tr, s2_val), meta, residuals(df, h, va, yv, rv, y)


def load_per_year(source: str, h: int, year: int, grid: list, root=CELLS) -> dict:
    """{якорь: {"curves": {бумага: кривая}, "n_val": строк}} по ячейкам источника якорей 2017…year (будущих якорей нет)."""
    out = {}
    for a in range(2017, year + 1):
        curves, n_val = load_curves(source, h, a, grid, root), 0
        for t in data.TICKERS:
            n_val += int(json.loads(store.paths(source, t, h, a, root)[1].read_text())["n_val"])
        out[a] = {"curves": curves, "n_val": n_val}
    return out


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS):
    """Одна ячейка ступени Т13 любого вида: (строки прогноза, мета, остатки валидации)."""
    kind, _, src = ST7[stage]
    if kind == "zero":
        return zero_cell(panel, stage, ticker, h, year, all_cols, n_jobs)
    if kind == "tune":
        return tune_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs)
    if kind == "common":
        pt, n, q = pick_common(load_curves(src, h, year, grid, root))
        out, meta, res = final_cell(panel, stage, ticker, h, year, all_cols, grid, pt, n, n_jobs)
        return out, {**meta, "qlike_val_mean17": q}, res
    per_year = load_per_year(src, h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    out, meta, res = final_cell(panel, stage, ticker, h, year, all_cols, grid, pt, n, n_jobs)
    return out, {**meta, "qlike_val_mean_years": q, "anchors": sorted(per_year),
                 "n_val_by_year": {a: v["n_val"] for a, v in per_year.items()}}, res
