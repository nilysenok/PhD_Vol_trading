"""Ячейка (ступень, бумага или «общая», h, якорь Y): настройка по п. 0.6 карточки, переобучение, прогноз года Y.

На каждую точку сетки — одно обучение на 2000 деревьев; кривая валидации QLIKE — в точках NS через iteration_range;
выбор по QLIKE валидации прогноза exp(ŷ). Итоговая модель — на всех строках п. 0.4. Поправки: s²-обуч (Т2а) — дисперсия
остатков ln RV итоговой модели на её обучающих строках; s²-вал (Т2б) — остатки года Y−1 модели настройки с выбранными (точка, n).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import xgboost as xgb

from . import windows
from .consts import EPS, FIXED, NS, STAGES, stage_cols
from .grid import check_params


def _dm(df: pd.DataFrame, cols: list, y: np.ndarray | None = None) -> xgb.DMatrix:
    return xgb.DMatrix(df[cols].to_numpy(dtype=np.float32), label=y, missing=np.nan)


def _qlike(rv: np.ndarray, yhat: np.ndarray) -> float:
    """Средний QLIKE прогноза exp(ŷ) (обрезка снизу EPS); строки rv <= 0 исключены (как evalq.align)."""
    ok = rv > 0
    r = rv[ok] / np.clip(np.exp(yhat[ok]), EPS, None)
    return float(np.mean(r - np.log(r) - 1.0))


def _var(rv: np.ndarray, y: np.ndarray, yhat: np.ndarray) -> float:
    """Дисперсия (ddof = 1) остатков ln RV; строки rv <= 0 исключены (ln не определён)."""
    ok = rv > 0
    return float(np.var((y - yhat)[ok], ddof=1)) if ok.sum() > 1 else float("nan")


def _train(point: dict, dtr: xgb.DMatrix, rounds: int, n_jobs: int) -> xgb.Booster:
    return xgb.train({**FIXED, **point, "max_depth": int(point["max_depth"]), "nthread": n_jobs}, dtr, num_boost_round=rounds)


def run_cell(panel: pd.DataFrame, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list,
             n_jobs: int = 1, _test_ns: tuple | None = None) -> tuple:
    """Возвращает (строки прогноза года Y, мета ячейки). `_test_ns` — только для тестов (боевой путь — NS, диапазон жёсткий)."""
    t0 = time.time()
    ns = NS if _test_ns is None else _test_ns
    _, pool, window = STAGES[stage]
    cols = stage_cols(stage, all_cols)
    for p in grid:
        check_params(p)
    if _test_ns is None:
        for n in ns:
            check_params(grid[0], n)
    df = panel if pool else panel[panel["ticker"] == ticker]
    df = df[df[f"y{h}"].notna()].reset_index(drop=True)
    rv = df[f"y{h}"].to_numpy(dtype=float)
    y = np.log(rv + EPS)
    m = windows.split(df["date"], df[f"tp{h}"], year, window)
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    if not (tr.any() and va.any() and fin.any() and te.any()):
        raise ValueError(f"пустое окно: {stage} {ticker} h{h} Y{year}: {int(tr.sum())}/{int(va.sum())}/{int(fin.sum())}/{int(te.sum())}")
    dtr, dva = _dm(df[tr], cols, y[tr]), _dm(df[va], cols)
    curve, val_hat = [], {}
    for i, p in enumerate(grid):
        bst = _train(p, dtr, max(ns), n_jobs)
        for n in ns:
            yh = bst.predict(dva, iteration_range=(0, n))
            val_hat[(i, n)] = yh
            curve.append((i, n, _qlike(rv[va], yh)))
    bi, bn, bq = min(curve, key=lambda r: (r[2], r[0], r[1]))
    best = grid[bi]
    check_params(best, None if _test_ns else bn)
    bst = _train(best, _dm(df[fin], cols, y[fin]), bn, n_jobs)
    yhat_tr = bst.predict(_dm(df[fin], cols), iteration_range=(0, bn))
    s2_tr = _var(rv[fin], y[fin], yhat_tr)
    s2_val = _var(rv[va], y[va], val_hat[(bi, bn)])
    out = df.loc[te, ["ticker", "date", f"tp{h}"]].rename(columns={f"tp{h}": "tdate"}).reset_index(drop=True)
    out["rv"], out["y"] = rv[te], y[te]
    out["yhat"] = bst.predict(_dm(df[te], cols), iteration_range=(0, bn))
    out["s2_tr"], out["s2_val"] = s2_tr, s2_val
    meta = {"stage": stage, "ticker": ticker, "h": h, "year": year, "point": bi, "n_estimators": bn, "params": best,
            "qlike_val_best": bq, "qlike_val": [[int(i), int(n), q] for i, n, q in curve], "n_train_tune": int(tr.sum()),
            "n_val": int(va.sum()), "n_train_final": int(fin.sum()), "n_test": int(te.sum()), "s2_tr": s2_tr, "s2_val": s2_val,
            "n_jobs": n_jobs, "seconds": round(time.time() - t0, 2)}
    return out, meta
