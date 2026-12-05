"""Ячейки ступеней круга 7, лист Л4: Т20л (степенная опора, окно 5,5 года) и Т20ок (опора Т18gp12, окно 5,5 года); деревья — как у Т18gp12.

Как `st14_cell`: опора (и пол у ок) оценена ТОЛЬКО на обучающих строках той модели, что прогнозирует, но у обоих вариантов — только на строках окна: дата t не раньше
«первый день периода модели − 66 месяцев» (период итоговой модели начинается 1 января Y, модели настройки — 1 января Y−1). Деревья учатся на расширяющемся окне (все
обучающие строки маски), base_margin = опора, вычисленная по коэффициентам окна для ВСЕХ строк (у ок — с границами v0 окна на всех строках). Метрики, s² и остатки — по
исходной цели. Т20л: в мета — число строк, где фильтр опоры заменил прогноз средним (`n_repl_*`); Т20ок: границы v0 и число строк вне границ. Прежние файлы не меняются.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import cell, windows
from .consts import CELLS, NS
from .grid import check_params
from .st6_ostatki import residuals
from .st6_pick import pick_multi
from .st7_cell import _final, _frame, _meta, _mk, _train, load_per_year
from .st12_cell import _prep
from .st14_har import bounds_of, fit as fit_gp, n_outside, predict as predict_gp, usable as usable_gp
from .st18_har import fit as fit_l, predict as predict_l, replaced, window_mask
from .st18_stages import ST18, cols_for


def _base(df, rv, y, fit_mask, first_day, var) -> SimpleNamespace:
    """Опора, оценённая на строках fit_mask ∩ окно: fn(mask) -> ln опоры строк; fitted; fb; win (маска окна); bounds (у ок)."""
    win = fit_mask & window_mask(df["date"], first_day)
    fb = float(np.mean(y[win]))
    if var == "l":
        f = fit_l(df, rv, win)
        return SimpleNamespace(fn=lambda mask: predict_l(df[mask], f, fb), fitted=f, fb=fb, win=win, bounds=None, coef=None if f is None else list(map(float, f["coef"])), floor=None)
    bounds, fitted = bounds_of(df[win]), fit_gp(df, y, win, "gp")
    return SimpleNamespace(fn=lambda mask: predict_gp(df[mask], fitted, fb, bounds), fitted=fitted, fb=fb, win=win, bounds=bounds,
                           coef=None if fitted[0] is None else list(map(float, fitted[0])), floor=fitted[1])


def _setup(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, root=CELLS) -> SimpleNamespace:
    sp = ST18[stage]
    df, rv, y, m = _prep(panel, ticker, h, year)
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    return SimpleNamespace(sp=sp, cols=cols_for(stage, h, year, all_cols, root), df=df, rv=rv, y=y, m=m, tr=tr, va=va, fin=fin, te=te,
                           btr=_base(df, rv, y, tr, windows.jan1(year - 1), sp["var"]), bfin=_base(df, rv, y, fin, windows.jan1(year), sp["var"]))


def _extra(c) -> dict:
    """Поля меты, зависящие от опоры: окно (строки, границы дат) и диагностика фильтра / границ."""
    d, ex = c.df, {"window_months": 66, "n_window_tune": int(c.btr.win.sum()), "n_window_final": int(c.bfin.win.sum()), "opora": c.sp["var"]}
    for tag, b in (("tune", c.btr), ("final", c.bfin)):
        ex[f"window_first_{tag}"] = str(d.loc[b.win, "date"].min().date()) if b.win.any() else None
    if c.sp["var"] == "l":
        return {**ex, "n_fit_tune": 0 if c.btr.fitted is None else c.btr.fitted["n"], "n_fit_final": 0 if c.bfin.fitted is None else c.bfin.fitted["n"],
                "n_repl_val": int(replaced(d[c.va], c.btr.fitted).sum()), "n_repl_test": int(replaced(d[c.te], c.bfin.fitted).sum()),
                "rank_tune": None if c.btr.fitted is None else c.btr.fitted["rank"], "rank_final": None if c.bfin.fitted is None else c.bfin.fitted["rank"]}
    return {**ex, "floor_tune": c.btr.floor, "floor_final": c.bfin.floor, "n_fit_tune": int(usable_gp(d[c.btr.win], "o", c.btr.floor).sum()),
            "n_fit_final": int(usable_gp(d[c.bfin.win], "o", c.bfin.floor).sum()), "v0_bounds_tune": list(c.btr.bounds), "v0_bounds_final": list(c.bfin.bounds),
            "n_clip_val": n_outside(d[c.va], c.btr.bounds), "n_clip_test": n_outside(d[c.te], c.bfin.bounds)}


def _meta18(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, **extra) -> dict:
    bases = ((c.btr.coef, c.btr.fb), (c.bfin.coef, c.bfin.fb))
    return _meta(stage, ticker, h, year, c.m, bases, s2_tr, s2_val, t0, n_jobs, n_features=len(c.cols), cols=list(c.cols), **_extra(c), **extra)


def zero_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, n_jobs: int = 1, root=CELLS):
    """T20x_0: ŷ = опора (итоговая регрессия окна); s²-обуч — остатки опоры на final_train, s²-вал — остатки опоры настройки на валидации."""
    t0 = time.time()
    c = _setup(panel, stage, ticker, h, year, all_cols, root)
    yv, yhat = c.btr.fn(c.va), c.bfin.fn(c.te)
    s2_tr, s2_val = cell._var(c.rv[c.fin], c.y[c.fin], c.bfin.fn(c.fin)), cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta18(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=None, n_estimators=0, params=None, qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def tune_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, _test_ns=None, root=CELLS):
    """Своя настройка по п. 0.6 с опорой: кривая валидации по n ∈ NS (опора валидации — окно tune_train), итоговая модель (опора — окно final_train)."""
    t0 = time.time()
    ns = NS if _test_ns is None else _test_ns
    for p in grid:
        check_params(p)
    if _test_ns is None:
        for n in ns:
            check_params(grid[0], n)
    c = _setup(panel, stage, ticker, h, year, all_cols, root)
    dtr, dva = _mk(c.df, c.tr, c.cols, c.btr.fn, c.y), _mk(c.df, c.va, c.cols, c.btr.fn)
    curve, val_hat = [], {}
    for i, p in enumerate(grid):
        bst = _train(p, dtr, max(ns), n_jobs)
        for n in ns:
            val_hat[(i, n)] = bst.predict(dva, iteration_range=(0, n))
            curve.append((i, n, cell._qlike(c.rv[c.va], val_hat[(i, n)])))
    bi, bn, bq = min(curve, key=lambda r: (r[2], r[0], r[1]))
    check_params(grid[bi], None if _test_ns else bn)
    yhat, s2_tr = _final(c.df, c.cols, c.rv, c.y, c.fin, c.te, c.bfin.fn, grid[bi], bn, n_jobs)
    yv = val_hat[(bi, bn)]
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta18(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=bi, n_estimators=bn, params=grid[bi], qlike_val_best=bq,
                   qlike_val=[[int(i), int(n), q] for i, n, q in curve])
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def final_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, pt: int, n: int, n_jobs: int = 1,
               _test: bool = False, root=CELLS):
    """Итоговая модель бумаги в заданной точке (pt, n); s²-вал и остатки — модель настройки (без года Y−1) с той же точкой и опорой окна tune_train."""
    t0 = time.time()
    check_params(grid[pt], None if _test else n)
    c = _setup(panel, stage, ticker, h, year, all_cols, root)
    yhat, s2_tr = _final(c.df, c.cols, c.rv, c.y, c.fin, c.te, c.bfin.fn, grid[pt], n, n_jobs)
    bv = _train(grid[pt], _mk(c.df, c.tr, c.cols, c.btr.fn, c.y), n, n_jobs)  # модель без валидационного года
    yv = bv.predict(_mk(c.df, c.va, c.cols, c.btr.fn), iteration_range=(0, n))
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta18(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=pt, n_estimators=n, params=grid[pt], common=True, source=c.sp["source"],
                   qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS, _test: bool = False):
    """Одна ячейка ступени круга 7: (строки прогноза, мета, остатки валидации). Общий выбор — по кривым источника якорей 2017…Y (равные веса годов)."""
    sp = ST18[stage]
    if sp["kind"] == "zero":
        return zero_cell(panel, stage, ticker, h, year, all_cols, n_jobs, root)
    if sp["kind"] == "tune":
        return tune_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs, None, root)
    per_year = load_per_year(sp["source"], h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    out, meta, res = final_cell(panel, stage, ticker, h, year, all_cols, grid, pt, n, n_jobs, _test, root)
    return out, {**meta, "qlike_val_mean_years": q, "anchors": sorted(per_year), "n_val_by_year": {a: v["n_val"] for a, v in per_year.items()}}, res
