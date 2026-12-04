"""Ячейки ступеней со скользящим окном: своя настройка (Т4х_W) и общий выбор точки сетки (Т6_4х_W).

Своя настройка — `cell.run_cell` (окно W берётся из `consts.STAGES[stage]`, имя вносит `st3_stages.register`). Общий выбор — как в
`st2_cell.common_cell`, но обе модели (итоговая и настройки без валидационного года) обучаются в окне W: `windows.split(..., W)`.
Кривые берутся ТОЛЬКО у ступени-источника с тем же W (`st3_stages.ST3`).
"""
from __future__ import annotations

import time

import numpy as np

from . import cell, consts, windows
from .consts import CELLS, EPS
from .grid import check_params
from .st2_cell import load_curves, pick_common
from .st3_stages import ST3


def tune_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, _test_ns=None):
    """Своя настройка по п. 0.6 в окне W: обучение настройки — W лет перед годом Y−1, итог — W лет перед годом Y."""
    out, meta = cell.run_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs, _test_ns)
    meta["window"], meta["n_features"] = ST3[stage][1], len(consts.stage_cols(stage, all_cols))
    return out, meta


def common_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, curves: dict, n_jobs: int = 1, _test: bool = False):
    """Итоговая модель бумаги с общей точкой пары (h, Y) в окне W: прогноз года Y, s²-обуч и s²-вал (модель настройки без года Y−1)."""
    t0 = time.time()
    cols, w = consts.stage_cols(stage, all_cols), ST3[stage][1]
    pt, n, mean_q = pick_common(curves)
    check_params(grid[pt], None if _test else n)
    df = panel[panel["ticker"] == ticker]
    df = df[df[f"y{h}"].notna()].reset_index(drop=True)
    rv = df[f"y{h}"].to_numpy(dtype=float)
    y = np.log(rv + EPS)
    m = windows.split(df["date"], df[f"tp{h}"], year, w)
    tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
    if not (tr.any() and va.any() and fin.any() and te.any()):
        raise ValueError(f"пустое окно: {stage} {ticker} h{h} Y{year}")
    p = grid[pt]
    bst = cell._train(p, cell._dm(df[fin], cols, y[fin]), n, n_jobs)
    s2_tr = cell._var(rv[fin], y[fin], bst.predict(cell._dm(df[fin], cols), iteration_range=(0, n)))
    bv = cell._train(p, cell._dm(df[tr], cols, y[tr]), n, n_jobs)  # модель без валидационного года
    yv = bv.predict(cell._dm(df[va], cols), iteration_range=(0, n))
    s2_val = cell._var(rv[va], y[va], yv)
    out = df.loc[te, ["ticker", "date", f"tp{h}"]].rename(columns={f"tp{h}": "tdate"}).reset_index(drop=True)
    out["rv"], out["y"] = rv[te], y[te]
    out["yhat"] = bst.predict(cell._dm(df[te], cols), iteration_range=(0, n))
    out["s2_tr"], out["s2_val"] = s2_tr, s2_val
    meta = {"stage": stage, "ticker": ticker, "h": h, "year": year, "point": pt, "n_estimators": n, "params": p, "common": True,
            "source": ST3[stage][2], "window": w, "qlike_val_mean17": mean_q, "qlike_val_best": cell._qlike(rv[va], yv),
            "n_features": len(cols), "n_train_tune": int(tr.sum()), "n_val": int(va.sum()), "n_train_final": int(fin.sum()),
            "n_test": int(te.sum()), "s2_tr": s2_tr, "s2_val": s2_val, "n_jobs": n_jobs, "seconds": round(time.time() - t0, 2)}
    return out, meta


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS):
    """Одна ячейка новой ступени: своя настройка (Т4х_W) или общий выбор по источнику (Т6_4х_W)."""
    src = ST3[stage][2]
    if src is None:
        return tune_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs)
    return common_cell(panel, stage, ticker, h, year, all_cols, grid, load_curves(src, h, year, grid, root), n_jobs)
