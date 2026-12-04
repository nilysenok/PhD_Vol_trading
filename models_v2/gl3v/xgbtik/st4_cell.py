"""Ячейки ступеней Т9 (опорный уровень): своя настройка T9х_х и общий выбор T6_9х_х.

Как `cell.run_cell` / `st2_cell.common_cell`, но у каждого DMatrix (обучение, валидация, итог, прогноз) есть base_margin = ln(x_t) опорного
признака своей бумаги на день t; base_score = 0, ŷ = base_margin + сумма деревьев. Если x_t ≤ 0 или пропуск — следующий признак цепочки,
иначе среднее ln RV ОБУЧАЮЩЕЙ части той модели, которая прогнозирует (настройка — обучение настройки, итог — итоговое обучение).
Кривая валидации считается с base_margin валидационных строк. s²-обуч и s²-вал — остатки ln(RV) − ŷ, как у прежних ступеней.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import xgboost as xgb

from . import cell, windows
from .consts import CELLS, EPS, FIXED, NS
from .grid import check_params
from .st2_cell import load_curves, pick_common
from .st4_stages import CHAINS, ST4, cols_of


def margin(df: pd.DataFrame, chain: tuple, fallback: float) -> np.ndarray:
    """ln(x_t) первого пригодного признака цепочки (x > 0, конечный), иначе `fallback`; без пропусков и бесконечностей."""
    out = np.full(len(df), np.nan)
    for c in chain:
        x = df[c].to_numpy(dtype=float)
        ok = np.isnan(out) & np.isfinite(x) & (x > 0)
        out[ok] = np.log(x[ok])
    out[np.isnan(out)] = fallback
    return out


def _dm(df: pd.DataFrame, cols: list, y: np.ndarray | None = None, bm: np.ndarray | None = None) -> xgb.DMatrix:
    return xgb.DMatrix(df[cols].to_numpy(dtype=np.float32), label=y, base_margin=bm, missing=np.nan)


def _mk(df: pd.DataFrame, mask: np.ndarray, cols: list, chain: tuple, fb: float, y: np.ndarray | None = None) -> xgb.DMatrix:
    d = df[mask]
    return _dm(d, cols, None if y is None else y[mask], margin(d, chain, fb))


def _train(point: dict, dtr: xgb.DMatrix, rounds: int, n_jobs: int) -> xgb.Booster:
    return xgb.train({**FIXED, **point, "max_depth": int(point["max_depth"]), "base_score": 0.0, "nthread": n_jobs}, dtr,
                     num_boost_round=rounds)


def _frame(df, te, h, rv, y, yhat, s2_tr, s2_val):
    out = df.loc[te, ["ticker", "date", f"tp{h}"]].rename(columns={f"tp{h}": "tdate"}).reset_index(drop=True)
    out["rv"], out["y"], out["yhat"] = rv[te], y[te], yhat
    out["s2_tr"], out["s2_val"] = s2_tr, s2_val
    return out


def _prep(panel, stage, ticker, h, year, all_cols):
    kind, o, _ = ST4[stage]
    cols, chain = cols_of(stage, all_cols), CHAINS[o]
    if chain[0] not in cols:
        raise ValueError(f"опорный признак {chain[0]} не среди входов ступени {stage}")
    df = panel[panel["ticker"] == ticker]
    df = df[df[f"y{h}"].notna()].reset_index(drop=True)
    rv = df[f"y{h}"].to_numpy(dtype=float)
    y = np.log(rv + EPS)
    m = windows.split(df["date"], df[f"tp{h}"], year, None)
    if not all(m[k].any() for k in ("tune_train", "tune_val", "final_train", "test")):
        raise ValueError(f"пустое окно: {stage} {ticker} h{h} Y{year}")
    return cols, chain, df, rv, y, m


def _final(df, cols, chain, rv, y, m, p, n, n_jobs):
    """Итоговая модель: обучение на final_train; (прогноз года Y, s²-обуч, среднее ln RV обучения)."""
    fin, te = m["final_train"], m["test"]
    fb_fin = float(np.mean(y[fin]))
    bst = _train(p, _mk(df, fin, cols, chain, fb_fin, y), n, n_jobs)
    s2_tr = cell._var(rv[fin], y[fin], bst.predict(_mk(df, fin, cols, chain, fb_fin), iteration_range=(0, n)))
    return bst.predict(_mk(df, te, cols, chain, fb_fin), iteration_range=(0, n)), s2_tr, fb_fin


def tune_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, _test_ns=None):
    """Своя настройка по п. 0.6 карточки с base_margin: кривая валидации по n ∈ NS, итоговая модель, s²-обуч и s²-вал."""
    t0 = time.time()
    ns = NS if _test_ns is None else _test_ns
    for p in grid:
        check_params(p)
    if _test_ns is None:
        for n in ns:
            check_params(grid[0], n)
    cols, chain, df, rv, y, m = _prep(panel, stage, ticker, h, year, all_cols)
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    fb_tr = float(np.mean(y[tr]))
    dtr, dva = _mk(df, tr, cols, chain, fb_tr, y), _mk(df, va, cols, chain, fb_tr)
    curve, val_hat = [], {}
    for i, p in enumerate(grid):
        bst = _train(p, dtr, max(ns), n_jobs)
        for n in ns:
            yh = bst.predict(dva, iteration_range=(0, n))
            val_hat[(i, n)] = yh
            curve.append((i, n, cell._qlike(rv[va], yh)))
    bi, bn, bq = min(curve, key=lambda r: (r[2], r[0], r[1]))
    check_params(grid[bi], None if _test_ns else bn)
    yhat, s2_tr, fb_fin = _final(df, cols, chain, rv, y, m, grid[bi], bn, n_jobs)
    s2_val = cell._var(rv[va], y[va], val_hat[(bi, bn)])
    meta = {"stage": stage, "ticker": ticker, "h": h, "year": year, "point": bi, "n_estimators": bn, "params": grid[bi],
            "opora": ST4[stage][1], "qlike_val_best": bq, "qlike_val": [[int(i), int(n), q] for i, n, q in curve],
            "n_features": len(cols), "n_train_tune": int(tr.sum()), "n_val": int(va.sum()), "n_train_final": int(fin.sum()),
            "n_test": int(te.sum()), "s2_tr": s2_tr, "s2_val": s2_val, "fallback_final": fb_fin, **_scale(df, fin, chain, fb_fin, y),
            "n_jobs": n_jobs, "seconds": round(time.time() - t0, 2)}
    return _frame(df, te, h, rv, y, yhat, s2_tr, s2_val), meta


def _scale(df, fin, chain, fb, y) -> dict:
    """Шкала опоры и цели на обучении итоговой модели (средние: base_margin и ln RV цели; доля строк с заменой)."""
    first = df.loc[fin, chain[0]].to_numpy(dtype=float)
    return {"bm_mean_final": float(np.mean(margin(df[fin], chain, fb))), "y_mean_final": float(np.mean(y[fin])),
            "share_replaced_final": float(np.mean(~(np.isfinite(first) & (first > 0))))}


def common_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, curves: dict, n_jobs: int = 1, _test: bool = False):
    """Итоговая модель бумаги с общей точкой пары (h, Y) и base_margin; s²-вал — модель настройки (без года Y−1) с той же точкой."""
    t0 = time.time()
    pt, n, mean_q = pick_common(curves)
    check_params(grid[pt], None if _test else n)
    cols, chain, df, rv, y, m = _prep(panel, stage, ticker, h, year, all_cols)
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    p = grid[pt]
    yhat, s2_tr, fb_fin = _final(df, cols, chain, rv, y, m, p, n, n_jobs)
    fb_tr = float(np.mean(y[tr]))
    bv = _train(p, _mk(df, tr, cols, chain, fb_tr, y), n, n_jobs)  # модель без валидационного года
    yv = bv.predict(_mk(df, va, cols, chain, fb_tr), iteration_range=(0, n))
    s2_val = cell._var(rv[va], y[va], yv)
    meta = {"stage": stage, "ticker": ticker, "h": h, "year": year, "point": pt, "n_estimators": n, "params": p, "common": True,
            "source": ST4[stage][2], "opora": ST4[stage][1], "qlike_val_mean17": mean_q, "qlike_val_best": cell._qlike(rv[va], yv),
            "n_features": len(cols), "n_train_tune": int(tr.sum()), "n_val": int(va.sum()), "n_train_final": int(fin.sum()),
            "n_test": int(te.sum()), "s2_tr": s2_tr, "s2_val": s2_val, "fallback_final": fb_fin, **_scale(df, fin, chain, fb_fin, y),
            "n_jobs": n_jobs, "seconds": round(time.time() - t0, 2)}
    return _frame(df, te, h, rv, y, yhat, s2_tr, s2_val), meta


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS):
    """Одна ячейка ступени Т9: своя настройка или общий выбор по источнику."""
    src = ST4[stage][2]
    if src is None:
        return tune_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs)
    return common_cell(panel, stage, ticker, h, year, all_cols, grid, load_curves(src, h, year, grid, root), n_jobs)
