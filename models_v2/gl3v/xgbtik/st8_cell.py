"""Ячейки ступеней круга 2 (Т14, Т6_14): как `st7_cell` (Т13), но опора и входы задаются таблицей `st8_stages.ST8`.

base_margin строки = α·опора + (1 − α)·fb (α = None — просто опора, как в Т13); fb — среднее ln RV строк обучения ТОЙ модели, что прогнозирует
(настройка и s²-вал — tune_train, итог — final_train). Опора — МНК `st8_har` (с j или без) на строках обучения модели; при окне W — только строки с датой
не раньше 1 января (Y_гран − W), Y_гран = Y (итоговая модель) или Y−1 (модель настройки); правая граница — та же, что у деревьев (t⁺ раньше года).
Деревья ВСЕГДА на расширяющемся окне (tune_train / final_train). Каждая ячейка возвращает остатки валидации (для Т2в), как у Т13.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from . import cell, windows
from .consts import CELLS, NS
from .grid import check_params
from .st2_cell import load_curves, pick_common
from .st6_ostatki import residuals
from .st7_cell import _final, _frame, _meta, _mk, _prep, _train
from .st7_har import usable
from .st8_har import fit, predict
from .st8_stages import ST8, cols_of


def _masks(df, m: dict, year: int, W) -> tuple:
    """(tr, va, fin, te — маски деревьев; ftr, ffin — строки регрессии опоры модели настройки / итоговой модели)."""
    d = df["date"].to_numpy()

    def win(mask, ygran):
        return mask if W is None else mask & (d >= np.datetime64(windows.jan1(ygran - W)))
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    return tr, va, fin, te, win(tr, year - 1), win(fin, year)


def _base(df, y: np.ndarray, tree_mask: np.ndarray, fit_mask: np.ndarray, sp: dict) -> tuple:
    """(опора строк по маске, коэффициенты, fb, число строк регрессии)."""
    coef, fb = fit(df, y, fit_mask, sp["jump"]), float(np.mean(y[tree_mask]))
    a = sp["alpha"]

    def f(mask):
        p = predict(df[mask], coef, fb, sp["jump"])
        return p if a is None else a * p + (1.0 - a) * fb
    return f, coef, fb, int(usable(df[fit_mask]).sum())


def _setup(panel, stage: str, ticker: str, h: int, year: int, all_cols: list) -> SimpleNamespace:
    sp = ST8[stage]
    _, df, rv, y, m = _prep(panel, ticker, h, year, all_cols)
    tr, va, fin, te, ftr, ffin = _masks(df, m, year, sp["W"])
    return SimpleNamespace(sp=sp, cols=cols_of(stage, all_cols), df=df, rv=rv, y=y, m=m, tr=tr, va=va, fin=fin, te=te,
                           btr=_base(df, y, tr, ftr, sp), bfin=_base(df, y, fin, ffin, sp))


def _meta8(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, **extra) -> dict:
    bases = ((c.btr[1], c.btr[2]), (c.bfin[1], c.bfin[2]))
    return _meta(stage, ticker, h, year, c.m, bases, s2_tr, s2_val, t0, n_jobs, n_features=len(c.cols), jump=c.sp["jump"], W=c.sp["W"],
                 alpha=c.sp["alpha"], n_fit_tune=c.btr[3], n_fit_final=c.bfin[3], **extra)


def tune_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, _test_ns=None):
    """Своя настройка по п. 0.6: кривая валидации по n ∈ NS (опора валидации — регрессия модели настройки), итоговая модель."""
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
    meta = _meta8(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=bi, n_estimators=bn, params=grid[bi], qlike_val_best=bq,
                  qlike_val=[[int(i), int(n), q] for i, n, q in curve])
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def final_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, pt: int, n: int, n_jobs: int = 1,
               _test: bool = False):
    """Итоговая модель бумаги в заданной точке (pt, n); s²-вал и остатки — модель настройки (без года Y−1) с той же точкой и опорой по ftr."""
    t0 = time.time()
    check_params(grid[pt], None if _test else n)
    c = _setup(panel, stage, ticker, h, year, all_cols)
    yhat, s2_tr = _final(c.df, c.cols, c.rv, c.y, c.fin, c.te, c.bfin[0], grid[pt], n, n_jobs)
    bv = _train(grid[pt], _mk(c.df, c.tr, c.cols, c.btr[0], c.y), n, n_jobs)  # модель без валидационного года
    yv = bv.predict(_mk(c.df, c.va, c.cols, c.btr[0]), iteration_range=(0, n))
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta8(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=pt, n_estimators=n, params=grid[pt], common=True,
                  source=c.sp["source"], qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS, _test: bool = False):
    """Одна ячейка ступени круга 2: (строки прогноза, мета, остатки валидации). Общий выбор — по кривым источника года Y−1 (`ST8[stage]["source"]`)."""
    sp = ST8[stage]
    if sp["kind"] == "tune":
        return tune_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs)
    pt, n, q = pick_common(load_curves(sp["source"], h, year, grid, root))
    out, meta, res = final_cell(panel, stage, ticker, h, year, all_cols, grid, pt, n, n_jobs, _test)
    return out, {**meta, "qlike_val_mean17": q}, res
