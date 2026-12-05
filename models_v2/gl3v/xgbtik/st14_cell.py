"""Ячейки ступеней круга 6 (Т18): как `st12_cell` (Т17о), но v0 строк валидации и прогноза ограничен границами v0 обучающих строк модели (`st14_har`), а у g12 / gp12 деревья
получают отобранные признаки (`st14_stages.cols_for`).

Границы считаются ОТДЕЛЬНО для модели настройки (по tune_train — для строк валидации и s²-вал) и для итоговой (по final_train — для строк прогнозного года): своя бумага,
свой якорь. Регрессия опоры (и пол у gp) оценена на обучающих строках той же модели, как в `st12_cell`; обучающие строки и деревья границами не затрагиваются. Метрики,
s² и остатки валидации — по исходной цели. В мета — границы обеих моделей и число строк валидации / прогноза вне границ (то, что ограничение задело): `n_clip_val`, `n_clip_test`.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import cell
from .consts import CELLS, NS
from .grid import check_params
from .st6_ostatki import residuals
from .st6_pick import pick_multi
from .st7_cell import _final, _frame, _meta, _mk, _train, load_per_year
from .st12_cell import _prep
from .st14_har import bounds_of, fit, n_outside, predict, usable
from .st14_stages import ST14, cols_for


def _base(df: pd.DataFrame, y: np.ndarray, fit_mask: np.ndarray, var: str, bounds: tuple) -> tuple:
    """(опора строк по маске, (коэффициенты, пол), fallback): регрессия оценена на строках fit_mask; v0 строк маски ограничен bounds."""
    fitted, fb = fit(df, y, fit_mask, var), float(np.mean(y[fit_mask]))
    return (lambda mask: predict(df[mask], fitted, fb, bounds)), fitted, fb


def _setup(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, root=CELLS) -> SimpleNamespace:
    sp = ST14[stage]
    df, rv, y, m = _prep(panel, ticker, h, year)
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    bd_tr, bd_fin = bounds_of(df[tr]), bounds_of(df[fin])
    return SimpleNamespace(sp=sp, cols=cols_for(stage, h, year, all_cols, root), df=df, rv=rv, y=y, m=m, tr=tr, va=va, fin=fin, te=te, bd=(bd_tr, bd_fin),
                           btr=_base(df, y, tr, sp["var"], bd_tr), bfin=_base(df, y, fin, sp["var"], bd_fin))


def _meta14(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, **extra) -> dict:
    bases = ((c.btr[1][0], c.btr[2]), (c.bfin[1][0], c.bfin[2]))
    var, (ft, ff) = c.sp["var"], (c.btr[1][1], c.bfin[1][1])
    return _meta(stage, ticker, h, year, c.m, bases, s2_tr, s2_val, t0, n_jobs, n_features=len(c.cols), cols=list(c.cols), var=var, floor_tune=ft, floor_final=ff,
                 n_fit_tune=int(usable(c.df[c.tr], "o", ft).sum()), n_fit_final=int(usable(c.df[c.fin], "o", ff).sum()),
                 v0_bounds_tune=list(c.bd[0]), v0_bounds_final=list(c.bd[1]), n_clip_val=n_outside(c.df[c.va], c.bd[0]), n_clip_test=n_outside(c.df[c.te], c.bd[1]), **extra)


def zero_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, n_jobs: int = 1, root=CELLS):
    """T18x_0: ŷ = опора (итоговая регрессия на final_train, границы final_train для строк года); s²-обуч — остатки опоры на final_train, s²-вал — остатки модели настройки."""
    t0 = time.time()
    c = _setup(panel, stage, ticker, h, year, all_cols, root)
    yv, yhat = c.btr[0](c.va), c.bfin[0](c.te)
    s2_tr, s2_val = cell._var(c.rv[c.fin], c.y[c.fin], c.bfin[0](c.fin)), cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta14(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=None, n_estimators=0, params=None, qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def tune_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, _test_ns=None, root=CELLS):
    """Своя настройка по п. 0.6 с опорой: кривая валидации по n ∈ NS (опора валидации — регрессия и границы tune_train), итоговая модель (регрессия и границы final_train)."""
    t0 = time.time()
    ns = NS if _test_ns is None else _test_ns
    for p in grid:
        check_params(p)
    if _test_ns is None:
        for n in ns:
            check_params(grid[0], n)
    c = _setup(panel, stage, ticker, h, year, all_cols, root)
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
    meta = _meta14(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=bi, n_estimators=bn, params=grid[bi], qlike_val_best=bq,
                   qlike_val=[[int(i), int(n), q] for i, n, q in curve])
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def final_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, pt: int, n: int, n_jobs: int = 1,
               _test: bool = False, root=CELLS):
    """Итоговая модель бумаги в заданной точке (pt, n); s²-вал и остатки — модель настройки (без года Y−1) с той же точкой, опорой, полом и границами по tune_train."""
    t0 = time.time()
    check_params(grid[pt], None if _test else n)
    c = _setup(panel, stage, ticker, h, year, all_cols, root)
    yhat, s2_tr = _final(c.df, c.cols, c.rv, c.y, c.fin, c.te, c.bfin[0], grid[pt], n, n_jobs)
    bv = _train(grid[pt], _mk(c.df, c.tr, c.cols, c.btr[0], c.y), n, n_jobs)  # модель без валидационного года
    yv = bv.predict(_mk(c.df, c.va, c.cols, c.btr[0]), iteration_range=(0, n))
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta14(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=pt, n_estimators=n, params=grid[pt], common=True, source=c.sp["source"],
                   qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS, _test: bool = False):
    """Одна ячейка ступени круга 6: (строки прогноза, мета, остатки валидации). Общий выбор — по кривым источника якорей 2017…Y (равные веса годов)."""
    sp = ST14[stage]
    if sp["kind"] == "zero":
        return zero_cell(panel, stage, ticker, h, year, all_cols, n_jobs, root)
    if sp["kind"] == "tune":
        return tune_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs, None, root)
    per_year = load_per_year(sp["source"], h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    out, meta, res = final_cell(panel, stage, ticker, h, year, all_cols, grid, pt, n, n_jobs, _test, root)
    return out, {**meta, "qlike_val_mean_years": q, "anchors": sorted(per_year), "n_val_by_year": {a: v["n_val"] for a, v in per_year.items()}}, res
