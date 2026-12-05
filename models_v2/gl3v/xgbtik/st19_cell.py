"""Ячейки ступеней круга 7, лист Л5: Т20ц — опора (состав Т18gp) и деревья (как Т18gp12) учатся на ln СРЕДНЕГО RV дней t+1…t+h своей бумаги (`st19_target`).

Как `st14_cell`, но: (1) цель обучения опоры и деревьев — ln(среднее RV + EPS); обучающая строка входит, только если известны все h дней (дата t+h раньше первого дня прогнозного периода, `windows.split`)
и среднее определено; (2) ПОПРАВКА — прогноз RV дня t+h: ŷ* = ŷ + средний остаток ln(RV_{t+h} + EPS) − ŷ по обучающим строкам той модели, что прогнозирует (настройка — tune_train, итог — final_train;
ŷ на обучающих строках — в выборке: опора + деревья); (3) метрики, s² и остатки валидации — по ЦЕЛИ МЕТРИКИ: RV одного дня t+h (`rv`, `y` ячейки), прогноз — ŷ*; s² = дисперсия остатков ln RV_{t+h} − ŷ*
обучающей части (ddof = 1). Выбор точки и n по кривой — по QLIKE прогноза exp(ŷ*) валидации (поправка входит в прогноз). Опора и границы v0 — как у Т18gp (`st14_har`): оценены на обучающих строках модели,
границы — только при прогнозе опоры. В мета: `bias_tune`, `bias_final` (средние остатки), `n_no_target_*` (обучающие строки без средней цели — исключены). Прежние файлы не меняются.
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
from .st7_cell import _frame, _meta, _mk, _train, load_per_year
from .st12_cell import _prep
from .st14_har import bounds_of, fit as fit_gp, n_outside, predict as predict_gp, usable as usable_gp
from .st19_stages import ST19, cols_for
from .st19_target import log_target, mean_residual


def _base(df: pd.DataFrame, ym: np.ndarray, mask: np.ndarray) -> SimpleNamespace:
    """Опора Т18gp, оценённая по средней цели ym на строках mask: fn(маска строк) -> ln опоры; fitted (коэффициенты, пол); fb; bounds."""
    bounds, fitted = bounds_of(df[mask]), fit_gp(df, ym, mask, "gp")
    fb = float(np.mean(ym[mask]))
    return SimpleNamespace(fn=lambda mk: predict_gp(df[mk], fitted, fb, bounds), fitted=fitted, fb=fb, bounds=bounds, coef=None if fitted[0] is None else list(map(float, fitted[0])),
                           floor=fitted[1])


def _setup(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, root=CELLS) -> SimpleNamespace:
    df, rv, y, m = _prep(panel, ticker, h, year)
    ym = log_target(df, panel, ticker, h)
    ok = np.isfinite(ym)
    miss = {k: int((m[k] & ~ok).sum()) for k in ("tune_train", "final_train")}
    m = {**m, "tune_train": m["tune_train"] & ok, "final_train": m["final_train"] & ok}
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    if not (tr.any() and fin.any()):
        raise ValueError(f"нет обучающих строк со средней целью: {ticker} h{h} Y{year}")
    return SimpleNamespace(sp=ST19[stage], cols=cols_for(stage, h, year, all_cols, root), df=df, rv=rv, y=y, ym=ym, m=m, tr=tr, va=va, fin=fin, te=te, miss=miss,
                           btr=_base(df, ym, tr), bfin=_base(df, ym, fin))


def _bias(c, mask: np.ndarray, pred: np.ndarray) -> float:
    """Средний остаток ln RV_{t+h} − ŷ по строкам mask (ŷ — прогноз модели на этих строках)."""
    return mean_residual(c.rv[mask], c.y[mask], pred)


def _meta19(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, bias_tune, bias_final, **extra) -> dict:
    d, bt, bf = c.df, c.btr, c.bfin
    return _meta(stage, ticker, h, year, c.m, ((bt.coef, bt.fb), (bf.coef, bf.fb)), s2_tr, s2_val, t0, n_jobs, n_features=len(c.cols), cols=list(c.cols), var="gp", floor_tune=bt.floor,
                 floor_final=bf.floor, n_fit_tune=int(usable_gp(d[c.tr], "o", bt.floor).sum()), n_fit_final=int(usable_gp(d[c.fin], "o", bf.floor).sum()), v0_bounds_tune=list(bt.bounds),
                 v0_bounds_final=list(bf.bounds), n_clip_val=n_outside(d[c.va], bt.bounds), n_clip_test=n_outside(d[c.te], bf.bounds), target="mean_rv", bias_tune=bias_tune, bias_final=bias_final,
                 n_no_target_tune=c.miss["tune_train"], n_no_target_final=c.miss["final_train"], **extra)


def zero_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, n_jobs: int = 1, root=CELLS):
    """T20c_0: ŷ* = опора (итоговая регрессия на final_train по средней цели) + средний остаток final_train; s²-вал и yv — опора настройки (tune_train) + средний остаток tune_train."""
    t0 = time.time()
    c = _setup(panel, stage, ticker, h, year, all_cols, root)
    b_fin = _bias(c, c.fin, c.bfin.fn(c.fin))
    b_tr = _bias(c, c.tr, c.btr.fn(c.tr))
    yhat, yv = c.bfin.fn(c.te) + b_fin, c.btr.fn(c.va) + b_tr
    s2_tr, s2_val = cell._var(c.rv[c.fin], c.y[c.fin], c.bfin.fn(c.fin) + b_fin), cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta19(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, b_tr, b_fin, point=None, n_estimators=0, params=None, qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def _final(c, p: dict, n: int, n_jobs: int):
    """Итоговая модель на final_train (цель — средняя RV): (ŷ* года Y, s²-обуч, средний остаток final_train)."""
    d_fin = _mk(c.df, c.fin, c.cols, c.bfin.fn, c.ym)
    bst = _train(p, d_fin, n, n_jobs)
    pf = bst.predict(d_fin, iteration_range=(0, n))
    b = _bias(c, c.fin, pf)
    yhat = bst.predict(_mk(c.df, c.te, c.cols, c.bfin.fn), iteration_range=(0, n)) + b
    return yhat, cell._var(c.rv[c.fin], c.y[c.fin], pf + b), b


def tune_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, _test_ns=None, root=CELLS):
    """Своя настройка по п. 0.6 с опорой: кривая валидации по n ∈ NS (ŷ* = ŷ + средний остаток tune_train модели; опора валидации — tune_train), итоговая модель."""
    t0 = time.time()
    ns = NS if _test_ns is None else _test_ns
    for p in grid:
        check_params(p)
    if _test_ns is None:
        for n in ns:
            check_params(grid[0], n)
    c = _setup(panel, stage, ticker, h, year, all_cols, root)
    dtr, dva = _mk(c.df, c.tr, c.cols, c.btr.fn, c.ym), _mk(c.df, c.va, c.cols, c.btr.fn)
    curve, val_hat, bias = [], {}, {}
    for i, p in enumerate(grid):
        bst = _train(p, dtr, max(ns), n_jobs)
        for n in ns:
            bias[(i, n)] = _bias(c, c.tr, bst.predict(dtr, iteration_range=(0, n)))
            val_hat[(i, n)] = bst.predict(dva, iteration_range=(0, n)) + bias[(i, n)]
            curve.append((i, n, cell._qlike(c.rv[c.va], val_hat[(i, n)])))
    bi, bn, bq = min(curve, key=lambda r: (r[2], r[0], r[1]))
    check_params(grid[bi], None if _test_ns else bn)
    yhat, s2_tr, b_fin = _final(c, grid[bi], bn, n_jobs)
    yv = val_hat[(bi, bn)]
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta19(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, bias[(bi, bn)], b_fin, point=bi, n_estimators=bn, params=grid[bi], qlike_val_best=bq,
                   qlike_val=[[int(i), int(n), q] for i, n, q in curve])
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def final_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, pt: int, n: int, n_jobs: int = 1, _test: bool = False, root=CELLS):
    """Итоговая модель бумаги в заданной точке (pt, n); s²-вал и остатки — модель настройки (без года Y−1) с той же точкой, опорой и средним остатком tune_train."""
    t0 = time.time()
    check_params(grid[pt], None if _test else n)
    c = _setup(panel, stage, ticker, h, year, all_cols, root)
    yhat, s2_tr, b_fin = _final(c, grid[pt], n, n_jobs)
    dtr = _mk(c.df, c.tr, c.cols, c.btr.fn, c.ym)
    bv = _train(grid[pt], dtr, n, n_jobs)  # модель без валидационного года
    b_tr = _bias(c, c.tr, bv.predict(dtr, iteration_range=(0, n)))
    yv = bv.predict(_mk(c.df, c.va, c.cols, c.btr.fn), iteration_range=(0, n)) + b_tr
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta19(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, b_tr, b_fin, point=pt, n_estimators=n, params=grid[pt], common=True, source=c.sp["source"],
                   qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS, _test: bool = False):
    """Одна ячейка ступени круга 7: (строки прогноза, мета, остатки валидации). Общий выбор — по кривым источника якорей 2017…Y (равные веса годов)."""
    sp = ST19[stage]
    if sp["kind"] == "zero":
        return zero_cell(panel, stage, ticker, h, year, all_cols, n_jobs, root)
    if sp["kind"] == "tune":
        return tune_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs, None, root)
    per_year = load_per_year(sp["source"], h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    out, meta, res = final_cell(panel, stage, ticker, h, year, all_cols, grid, pt, n, n_jobs, _test, root)
    return out, {**meta, "qlike_val_mean_years": q, "anchors": sorted(per_year), "n_val_by_year": {a: v["n_val"] for a, v in per_year.items()}}, res
