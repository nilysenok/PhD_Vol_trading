"""Ячейки новых ступеней: своя настройка (Т7, Т5а) и общий выбор точки сетки (Т6, Т7-6, Т6-5а).

Своя настройка — `cell.run_cell` с другой сеткой и набором входов. Общий выбор: для пары (h, якорь Y) по сохранённым кривым
валидации (год Y−1) ячеек ступени-источника берётся одна точка (сетка, n_estimators) с минимумом СРЕДНЕГО по бумагам QLIKE
(равные веса бумаг, форма exp); затем каждая бумага обучается на строках п. 0.4 карточки с этой точкой.
s²-вал — дисперсия остатков года Y−1 модели без этого года (обучение настройки) с той же общей точкой.
"""
from __future__ import annotations

import json
import time

import numpy as np

from models_v2.gl3v.common import data

from . import cell, store, windows
from .consts import CELLS, EPS
from .grid import check_params
from .st2_stages import ST2, cols_of


def tune_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, _test_ns=None):
    """Своя настройка по п. 0.6: сетка `grid`, входы ступени; обучение, окна и очистка — `cell.run_cell` (ступень-основа T3a, без окна)."""
    cols = cols_of(stage, all_cols)
    out, meta = cell.run_cell(panel, "T3a", ticker, h, year, cols, grid, n_jobs, _test_ns)
    assert meta["stage"] == "T3a"
    meta["stage"], meta["n_features"] = stage, len(cols)
    return out, meta


def pick_common(curves: dict) -> tuple:
    """curves: бумага -> [[точка, n, QLIKE_вал], ...]. Возвращает (точка, n, среднее по бумагам): минимум среднего по бумагам.

    Ничья — меньшая точка, затем меньшее n. Бумаги входят с равными весами; наборы (точка, n) у бумаг должны совпадать.
    """
    if not curves:
        raise ValueError("нет кривых")
    maps = {t: {(int(i), int(n)): float(q) for i, n, q in c} for t, c in curves.items()}
    keys = set(next(iter(maps.values())))
    if any(set(m) != keys for m in maps.values()):
        raise ValueError("наборы (точка, n) у бумаг различаются")
    mean = {k: float(np.mean([m[k] for m in maps.values()])) for k in keys}
    if not all(np.isfinite(v) for v in mean.values()):
        raise ValueError("нечисловой QLIKE валидации в кривых")
    best = min(mean, key=lambda k: (mean[k], k[0], k[1]))
    return best[0], best[1], mean[best]


def load_curves(source: str, h: int, year: int, grid: list, root=CELLS) -> dict:
    """Кривые валидации 17 бумаг ступени-источника для (h, Y); проверка: ячейки той же пары, выбранная точка = точке сетки."""
    out = {}
    for t in data.TICKERS:
        _, js = store.paths(source, t, h, year, root)
        meta = json.loads(js.read_text())
        assert (meta["stage"], meta["ticker"], meta["h"], meta["year"]) == (source, t, h, year), f"чужая ячейка {js}"
        assert meta["params"] == grid[meta["point"]], f"сетка источника иная: {js}"
        out[t] = meta["qlike_val"]
    return out


def common_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, curves: dict, n_jobs: int = 1, _test: bool = False):
    """Итоговая модель бумаги с общей точкой пары (h, Y): прогноз года Y, s²-обуч и s²-вал. Окна — `windows.split` без окна W.

    `_test` — только для тестов: n вне 500–2000 допустим (боевой путь — диапазон таблицы 2.6 жёсткий).
    """
    t0 = time.time()
    cols = cols_of(stage, all_cols)
    pt, n, mean_q = pick_common(curves)
    check_params(grid[pt], None if _test else n)
    df = panel[panel["ticker"] == ticker]
    df = df[df[f"y{h}"].notna()].reset_index(drop=True)
    rv = df[f"y{h}"].to_numpy(dtype=float)
    y = np.log(rv + EPS)
    m = windows.split(df["date"], df[f"tp{h}"], year, None)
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
    meta = {"stage": stage, "ticker": ticker, "h": h, "year": year, "point": pt, "n_estimators": n, "params": p,
            "common": True, "source": ST2[stage][2], "qlike_val_mean17": mean_q, "qlike_val_best": cell._qlike(rv[va], yv),
            "n_features": len(cols), "n_train_tune": int(tr.sum()), "n_val": int(va.sum()), "n_train_final": int(fin.sum()),
            "n_test": int(te.sum()), "s2_tr": s2_tr, "s2_val": s2_val, "n_jobs": n_jobs, "seconds": round(time.time() - t0, 2)}
    return out, meta


def run_stage_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS):
    """Одна ячейка любой новой ступени: своя настройка или общий выбор по источнику."""
    src = ST2[stage][2]
    if src is None:
        return tune_cell(panel, stage, ticker, h, year, all_cols, grid, n_jobs)
    return common_cell(panel, stage, ticker, h, year, all_cols, grid, load_curves(src, h, year, grid, root), n_jobs)

