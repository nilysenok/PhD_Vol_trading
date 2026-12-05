"""Ячейки ступеней круга 5 (Т17): как `st11_cell` (Т16), но опора — МНК на компонентах варианта (`st12_har`: l — короткие лаги, p — пол, o — объём).

Компоненты d0, w0, m0, sn0, d1, d2, v0 считаются по ВСЕЙ панели, по каждой бумаге отдельно, до выбора бумаги, фильтра целей и масок окон (`_prep`). Опора (и пол у p)
оценена ТОЛЬКО на обучающих строках той модели, что прогнозирует: настройка и s²-вал — tune_train (без валидационного года), итог — final_train; для строк валидации
и прогнозного года — те же коэффициенты и тот же пол. base_score = 0, ŷ = опора + деревья; деревья учатся на ИСХОДНОЙ ln(RV + EPS) с base_margin = опора, то есть на остатке
«исходная цель − опора»; метрики и остатки валидации — по исходной цели. Замена опоры при непригодных регрессорах — среднее исходного ln RV обучающих строк модели.
Каждая ячейка возвращает остатки валидации (модель без валидационного года) — файл `ostatki/` для формы Т2в.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import cell, windows
from .consts import CELLS, EPS, NS
from .grid import check_params
from .st6_ostatki import residuals
from .st6_pick import pick_multi
from .st7_cell import _final, _frame, _meta, _mk, _train, load_per_year
from .st12_har import components, fit, predict, usable
from .st12_stages import ST12, cols_of


def _prep(panel: pd.DataFrame, ticker: str, h: int, year: int):
    c = components(panel)  # по строкам каждой бумаги, по всем её дням, до любой обрезки
    df = panel[panel["ticker"] == ticker].join(c)
    df = df[df[f"y{h}"].notna()].reset_index(drop=True)
    rv = df[f"y{h}"].to_numpy(dtype=float)
    y = np.log(rv + EPS)
    m = windows.split(df["date"], df[f"tp{h}"], year, None)
    if not all(m[k].any() for k in ("tune_train", "tune_val", "final_train", "test")):
        raise ValueError(f"пустое окно: {ticker} h{h} Y{year}")
    return df, rv, y, m


def _base(df: pd.DataFrame, y: np.ndarray, fit_mask: np.ndarray, var: str) -> tuple:
    """(опора строк по маске, (коэффициенты, пол), fallback): регрессия и пол оценены на строках fit_mask."""
    fitted, fb = fit(df, y, fit_mask, var), float(np.mean(y[fit_mask]))
    return (lambda mask: predict(df[mask], fitted, fb, var)), fitted, fb


def _setup(panel, stage: str, ticker: str, h: int, year: int, all_cols: list) -> SimpleNamespace:
    sp = ST12[stage]
    df, rv, y, m = _prep(panel, ticker, h, year)
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    return SimpleNamespace(sp=sp, cols=cols_of(all_cols), df=df, rv=rv, y=y, m=m, tr=tr, va=va, fin=fin, te=te,
                           btr=_base(df, y, tr, sp["var"]), bfin=_base(df, y, fin, sp["var"]))


def _meta12(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, **extra) -> dict:
    bases = ((c.btr[1][0], c.btr[2]), (c.bfin[1][0], c.bfin[2]))
    var = c.sp["var"]
    return _meta(stage, ticker, h, year, c.m, bases, s2_tr, s2_val, t0, n_jobs, n_features=len(c.cols), var=var, floor_tune=c.btr[1][1], floor_final=c.bfin[1][1],
                 n_fit_tune=int(usable(c.df[c.tr], var, c.btr[1][1]).sum()), n_fit_final=int(usable(c.df[c.fin], var, c.bfin[1][1]).sum()), **extra)


def zero_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, n_jobs: int = 1):
    """T17x_0: ŷ = опора (итоговая регрессия на final_train); s²-обуч — остатки опоры на final_train, s²-вал — остатки регрессии настройки на валидации."""
    t0 = time.time()
    c = _setup(panel, stage, ticker, h, year, all_cols)
    yv, yhat = c.btr[0](c.va), c.bfin[0](c.te)
    s2_tr, s2_val = cell._var(c.rv[c.fin], c.y[c.fin], c.bfin[0](c.fin)), cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta12(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=None, n_estimators=0, params=None, qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def tune_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, _test_ns=None):
    """Своя настройка по п. 0.6 с опорой: кривая валидации по n ∈ NS (опора валидации — регрессия на tune_train), итоговая модель."""
    t0 = time.time()
    ns = NS if _test_ns is None else _test_ns
    for p in grid:
        check_params(p)
    if _test_ns is None:
        for n in ns:
            check_params(grid[0], n)
    c = _setup(panel, stage, ticker, h, year, all_cols)
    dtr, dva = _mk(c.df, c.tr, c.cols, c.btr[0], c.y), _mk(c.df, c.va, c.cols, c.btr[0])
    curve, val_hat = [], {}
    for i, p in enumerate(grid):
        bst = _train(p, dtr, max(ns), n_jobs)
        for n in ns:
            val_hat[(i, n)] = bst.predict(dva, iteration_range=(0, n))
            curve.append((i, n, cell._qlike(c.rv[c.va], val_hat[(i, n)])))
    bi, bn, bq = min(curve, key=lambda r: (r[2], r[0], r[1]))
    check_params(grid[bi], None if _test_ns else bn)
    yhat, s2_tr = _final(c.df, c.cols, c.rv, c.y, c.fin, c.te, c.bfin[0], grid[bi], bn, n_jobs)
    yv = val_hat[(bi, bn)]
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta12(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=bi, n_estimators=bn, params=grid[bi], qlike_val_best=bq,
                   qlike_val=[[int(i), int(n), q] for i, n, q in curve])
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def final_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, pt: int, n: int, n_jobs: int = 1,
               _test: bool = False):
    """Итоговая модель бумаги в заданной точке (pt, n); s²-вал и остатки — модель настройки (без года Y−1) с той же точкой, опорой и полом по tune_train."""
    t0 = time.time()
    check_params(grid[pt], None if _test else n)
    c = _setup(panel, stage, ticker, h, year, all_cols)
    yhat, s2_tr = _final(c.df, c.cols, c.rv, c.y, c.fin, c.te, c.bfin[0], grid[pt], n, n_jobs)
    bv = _train(grid[pt], _mk(c.df, c.tr, c.cols, c.btr[0], c.y), n, n_jobs)  # модель без валидационного года
    yv = bv.predict(_mk(c.df, c.va, c.cols, c.btr[0]), iteration_range=(0, n))
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta12(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=pt, n_estimators=n, params=grid[pt], common=True, source=c.sp["source"],
                   qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS, _test: bool = False):
    """Одна ячейка ступени круга 5: (строки прогноза, мета, остатки валидации). Общий выбор — по кривым источника якорей 2017…Y (равные веса годов)."""
    sp = ST12[stage]
    if sp["kind"] == "zero":
        return zero_cell(panel, stage, ticker, h, year, all_cols, n_jobs)
    if sp["kind"] == "tune":
        return tune_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs)
    per_year = load_per_year(sp["source"], h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    out, meta, res = final_cell(panel, stage, ticker, h, year, all_cols, grid, pt, n, n_jobs, _test)
    return out, {**meta, "qlike_val_mean_years": q, "anchors": sorted(per_year), "n_val_by_year": {a: v["n_val"] for a, v in per_year.items()}}, res
