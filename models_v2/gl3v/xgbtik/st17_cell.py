"""Ячейки листа Л3 круга 7: Т20г (gamma), Т20м (монотонность), Т20мс (ансамбль). Основа — `st14_cell` ступени T18gp12 (опора, границы v0, пол, окна, входы деревьев).

Отличие обучения от `st14_cell` — только параметры xgboost: gamma из сочетания (точка, gamma) и monotone_constraints (+1 по LEVEL среди входов якоря). Кривая валидации — как в `st14_cell.tune_cell`
(по n ∈ NS через iteration_range). Т20г: кривая gamma = 0 берётся из готовых ячеек T18gp12_5 (`curve0`: {(точка Т5, n): QLIKE}); `curve0=None` — обучается и gamma = 0 (сверка, тесты).
Если лучшее сочетание ячейки имеет gamma = 0, его модель обучается один раз ради прогноза валидации (кривую это не меняет).
Т20мс: прогноз = полусумма ŷ, s²-обуч и s²-вал двух готовых ячеек; остатки валидации — по полусумме их ŷ (форма Т2в ансамбля — по остаткам ансамбля, а не среднее двух s²).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import xgboost as xgb

from . import cell, store
from .consts import CELLS, FIXED, NS
from .grid import check_params
from .st6_ostatki import paths as opaths, residuals
from .st6_pick import pick_multi
from .st6_stages import jread
from .st7_cell import _frame, _mk, load_per_year
from .st14_cell import _meta14, _setup
from .st17_stages import BASE_STAGE, PARTS_MS, ST17, combos, grid_of, mono_vec


def _train(point: dict, dtr: xgb.DMatrix, rounds: int, n_jobs: int, mono: tuple | None = None) -> xgb.Booster:
    """Как `st7_cell._train` (gamma — из точки, иначе FIXED), плюс monotone_constraints."""
    prm = {**FIXED, **point, "max_depth": int(point["max_depth"]), "base_score": 0.0, "nthread": n_jobs}
    if mono is not None:
        prm["monotone_constraints"] = "(" + ",".join(str(int(v)) for v in mono) + ")"
    return xgb.train(prm, dtr, num_boost_round=rounds)


def _final(c, p: dict, n: int, n_jobs: int, mono):
    """Итоговая модель на final_train с опорой bfin: (прогноз года Y, s²-обуч)."""
    bst = _train(p, _mk(c.df, c.fin, c.cols, c.bfin[0], c.y), n, n_jobs, mono)
    s2_tr = cell._var(c.rv[c.fin], c.y[c.fin], bst.predict(_mk(c.df, c.fin, c.cols, c.bfin[0]), iteration_range=(0, n)))
    return bst.predict(_mk(c.df, c.te, c.cols, c.bfin[0]), iteration_range=(0, n)), s2_tr


def load_curve0(ticker: str, h: int, year: int, root=CELLS) -> dict:
    """{(точка Т5, n): QLIKE} из готовой ячейки T18gp12_5 той же (бумага, h, якорь)."""
    m = jread(store.paths(BASE_STAGE, ticker, h, year, root)[1])
    if m is None:
        raise FileNotFoundError(f"нет ячейки {BASE_STAGE} {ticker} h{h} Y{year}")
    assert (m["ticker"], m["h"], m["year"]) == (ticker, h, year), "чужая ячейка"
    return {(int(i), int(n)): float(q) for i, n, q in m["qlike_val"]}


def curve_of(c, cmb: list, ns: tuple, n_jobs: int, mono, curve0: dict | None, skip0: bool) -> tuple:
    """(кривая [(номер, n, QLIKE)], прогнозы валидации {(номер, n): ŷ}); сочетание с gamma = 0 при skip0 берёт QLIKE из curve0 и не обучается."""
    dtr, dva = _mk(c.df, c.tr, c.cols, c.btr[0], c.y), _mk(c.df, c.va, c.cols, c.btr[0])
    curve, val_hat = [], {}
    for i, (p, src) in enumerate(cmb):
        if skip0 and p.get("gamma") == 0.0:
            curve += [(i, n, curve0[(src, n)]) for n in ns]
            continue
        bst = _train(p, dtr, max(ns), n_jobs, mono)
        for n in ns:
            val_hat[(i, n)] = bst.predict(dva, iteration_range=(0, n))
            curve.append((i, n, cell._qlike(c.rv[c.va], val_hat[(i, n)])))
    return curve, val_hat


def tune_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, t5: list, n_jobs: int = 1, _test_ns=None, curve0=None, root=CELLS, _cmb=None):
    """T20g_5 (кривые по 16 сочетаниям; curve0 — gamma = 0 из T18gp12_5) и T20m_5 (вся сетка Т5, монотонность). Возвращает (строки, мета, остатки валидации)."""
    t0, sp = time.time(), ST17[stage]
    ns = NS if _test_ns is None else _test_ns
    cmb = _cmb or (combos(t5) if sp["kind"] == "tuneg" else [(p, i) for i, p in enumerate(t5)])
    for p, _ in cmb:
        check_params(p, None if _test_ns else max(ns))
    c = _setup(panel, BASE_STAGE, ticker, h, year, all_cols, root)
    mono = mono_vec(c.cols) if sp["mono"] else None
    curve, val_hat = curve_of(c, cmb, ns, n_jobs, mono, curve0, sp["kind"] == "tuneg" and curve0 is not None)
    bi, bn, bq = min(curve, key=lambda r: (r[2], r[0], r[1]))
    best = cmb[bi][0]
    check_params(best, None if _test_ns else bn)
    if (bi, bn) not in val_hat:  # лучшее сочетание — из готовой кривой gamma = 0: модель нужна ради прогноза валидации
        bst = _train(best, _mk(c.df, c.tr, c.cols, c.btr[0], c.y), bn, n_jobs, mono)
        val_hat[(bi, bn)] = bst.predict(_mk(c.df, c.va, c.cols, c.btr[0]), iteration_range=(0, bn))
    yhat, s2_tr = _final(c, best, bn, n_jobs, mono)
    yv = val_hat[(bi, bn)]
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta14(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=bi, n_estimators=bn, params=best, gamma=best.get("gamma", 0.0), monotone=mono and list(mono),
                   qlike_val_best=bq, qlike_val=[[int(i), int(n), q] for i, n, q in curve], gamma0_reused=bool(sp["kind"] == "tuneg" and curve0 is not None))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def final_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, pt: int, n: int, n_jobs: int = 1, _test: bool = False, root=CELLS):
    """Итоговая модель бумаги в сочетании pt (номер в `grid`), n деревьев; s²-вал и остатки — модель настройки (без года Y−1) с тем же сочетанием, опорой, полом и границами по tune_train."""
    t0, sp = time.time(), ST17[stage]
    check_params(grid[pt], None if _test else n)
    c = _setup(panel, BASE_STAGE, ticker, h, year, all_cols, root)
    mono = mono_vec(c.cols) if sp["mono"] else None
    yhat, s2_tr = _final(c, grid[pt], n, n_jobs, mono)
    bv = _train(grid[pt], _mk(c.df, c.tr, c.cols, c.btr[0], c.y), n, n_jobs, mono)  # модель без валидационного года
    yv = bv.predict(_mk(c.df, c.va, c.cols, c.btr[0]), iteration_range=(0, n))
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta14(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=pt, n_estimators=n, params=grid[pt], gamma=grid[pt].get("gamma", 0.0), monotone=mono and list(mono), common=True,
                   source=sp["source"], qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def ms_cell(stage: str, ticker: str, h: int, year: int, root=CELLS, parts: tuple = PARTS_MS):
    """T12_20ms: полусумма ŷ, s²-обуч, s²-вал двух готовых ячеек (строки совпадают по (бумага, дата)); остатки валидации — по полусумме ŷ."""
    t0 = time.time()
    a, b = (pd.read_parquet(store.paths(p, ticker, h, year, root)[0]) for p in parts)
    ra, rb = (pd.read_parquet(opaths(p, ticker, h, year, root)[0]) for p in parts)
    out, res = _half(a, b, ["s2_tr", "s2_val"]), _half(ra, rb, [])
    meta = {"stage": stage, "ticker": ticker, "h": h, "year": year, "n_test": int(len(out)), "s2_tr": float(out["s2_tr"].iloc[0]), "s2_val": float(out["s2_val"].iloc[0]),
            "point": None, "n_estimators": 0, "params": None, "parts": list(parts), "seconds": round(time.time() - t0, 2)}
    return out, meta, res


def _half(a: pd.DataFrame, b: pd.DataFrame, extra: list) -> pd.DataFrame:
    """Строки a и b по ключу (бумага, дата, дата цели); yhat и столбцы extra — полусумма; rv и y обязаны совпасть."""
    k = ["ticker", "date", "tdate"]
    m = a.merge(b, on=k, suffixes=("", "_b"), validate="one_to_one")
    if not (len(m) == len(a) == len(b)):
        raise ValueError("строки двух ячеек ансамбля не совпадают")
    if not (np.allclose(m["rv"], m["rv_b"]) and np.allclose(m["y"], m["y_b"])):
        raise ValueError("цели двух ячеек ансамбля различаются")
    for col in ["yhat"] + extra:
        m[col] = (m[col] + m[col + "_b"]) / 2
    return m[[c for c in a.columns]].reset_index(drop=True)


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, t5: list, n_jobs: int = 1, root=CELLS, _test: bool = False):
    """Одна ячейка ступени листа Л3: (строки прогноза, мета, остатки валидации). Общий выбор — по кривым источника якорей 2017…Y (равные веса годов)."""
    sp = ST17[stage]
    if sp["kind"] == "ms":
        return ms_cell(stage, ticker, h, year, root)
    if sp["kind"] in ("tuneg", "tunem"):
        return tune_cell(panel, stage, ticker, h, year, all_cols, t5, n_jobs, None, load_curve0(ticker, h, year, root) if sp["kind"] == "tuneg" else None, root)
    grid = grid_of(stage, t5)
    per_year = load_per_year(sp["source"], h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    out, meta, res = final_cell(panel, stage, ticker, h, year, all_cols, grid, pt, n, n_jobs, _test, root)
    return out, {**meta, "qlike_val_mean_years": q, "anchors": sorted(per_year), "n_val_by_year": {a: v["n_val"] for a, v in per_year.items()}}, res
