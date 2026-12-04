"""Ячейки листа Т-ступени-6: итоговая модель Т12 / Т11 в общей точке по всем прошлым валидациям, кривая Т11 на отобранном наборе, total_gain T6_5a.

final_cell — как `st2_cell.common_cell` (расширяющееся окно, s²-обуч, s²-вал), но входы задаёт вызывающий и дополнительно возвращаются остатки
валидационного года модели без этого года (для Т2в). curve_cell — только кривая валидации (QLIKE, форма exp) по сетке Т5 × NS на наборе входов.
gain_cell — переобучает итоговую модель T6_5a якоря Y (точка из её json), сверяет прогноз с сохранённым и отдаёт total_gain по признакам.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import cell, consts, store, windows
from .consts import CELLS, EPS, NS
from .grid import check_params
from .st6_ostatki import cell_json, residuals
from .st6_pick import pick_multi
from .st6_stages import FIRST, GAIN_SRC, ST6, cols_for, load_per_year


def _panel(panel: pd.DataFrame, ticker: str, h: int):
    df = panel[panel["ticker"] == ticker]
    df = df[df[f"y{h}"].notna()].reset_index(drop=True)
    rv = df[f"y{h}"].to_numpy(dtype=float)
    return df, rv, np.log(rv + EPS)


def final_cell(panel, stage: str, ticker: str, h: int, year: int, cols: list, grid: list, pt: int, n: int, n_jobs: int = 1,
               _test: bool = False):
    """(строки прогноза года Y, мета, остатки валидационного года) для точки (pt, n); `_test` — n вне 500–2000 допустим (только тесты)."""
    t0 = time.time()
    check_params(grid[pt], None if _test else n)
    df, rv, y = _panel(panel, ticker, h)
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
    meta = {"stage": stage, "ticker": ticker, "h": h, "year": year, "point": pt, "n_estimators": n, "params": p, "common": True,
            "cols": list(cols), "n_features": len(cols), "qlike_val_best": cell._qlike(rv[va], yv), "n_train_tune": int(tr.sum()),
            "n_val": int(va.sum()), "n_train_final": int(fin.sum()), "n_test": int(te.sum()), "s2_tr": s2_tr, "s2_val": s2_val,
            "n_jobs": n_jobs, "seconds": round(time.time() - t0, 2)}
    return out, meta, residuals(df, h, va, yv, rv, y)


def run_final(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS,
              _test: bool = False):
    """Ячейка Т12 / Т11: общая точка по кривым якорей 2017…Y своей ступени, входы якоря Y; возвращает (прогнозы, мета, остатки)."""
    per_year = load_per_year(stage, h, year, grid, root)
    pt, n, score = pick_multi(per_year)
    out, meta, res = final_cell(panel, stage, ticker, h, year, cols_for(stage, h, year, all_cols, root), grid, pt, n, n_jobs, _test)
    meta.update(source="T5a", k=ST6[stage], qlike_val_mean_years=score, anchors=sorted(per_year),
                n_val_by_year={a: v["n_val"] for a, v in per_year.items()})
    ref = cell_json(GAIN_SRC, ticker, h, year, root)
    if year == FIRST and ref is not None:  # проверка: на якоре 2017 общая точка = T6_5a
        assert (ref["point"], ref["n_estimators"]) == (pt, n), f"{stage} {ticker} h{h}: якорь 2017 не совпал с {GAIN_SRC}"
    return out, meta, res


def curve_cell(panel, ticker: str, h: int, year: int, cols: list, grid: list, n_jobs: int = 1, _test_ns=None) -> dict:
    """Кривая валидации (QLIKE exp) бумаги на наборе `cols`: обучение настройки (t⁺ раньше года Y−1), валидация — год Y−1; точки grid × NS."""
    t0, ns = time.time(), NS if _test_ns is None else _test_ns
    for p in grid:
        check_params(p)
    df, rv, y = _panel(panel, ticker, h)
    m = windows.split(df["date"], df[f"tp{h}"], year, None)
    tr, va = m["tune_train"], m["tune_val"]
    if not (tr.any() and va.any()):
        raise ValueError(f"пустое окно кривой: {ticker} h{h} Y{year}")
    dtr, dva = cell._dm(df[tr], cols, y[tr]), cell._dm(df[va], cols)
    curve = []
    for i, p in enumerate(grid):
        bst = cell._train(p, dtr, max(ns), n_jobs)
        curve += [[i, int(n), cell._qlike(rv[va], bst.predict(dva, iteration_range=(0, n)))] for n in ns]
    return {"ticker": ticker, "h": h, "year": year, "cols": list(cols), "qlike_val": curve, "n_val": int(va.sum()),
            "n_train_tune": int(tr.sum()), "n_jobs": n_jobs, "seconds": round(time.time() - t0, 2)}


def gain_cell(panel, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS) -> dict:
    """total_gain признаков итоговой модели T6_5a якоря Y (обучение t⁺ раньше года Y, точка из json ячейки); прогноз года Y сверяется с ячейкой."""
    own = consts.stage_cols("T3a", all_cols)
    meta = cell_json(GAIN_SRC, ticker, h, year, root)
    p, n = meta["params"], int(meta["n_estimators"])
    assert p == grid[meta["point"]], f"сетка иная: {GAIN_SRC} {ticker} h{h} Y{year}"
    df, rv, y = _panel(panel, ticker, h)
    m = windows.split(df["date"], df[f"tp{h}"], year, None)
    bst = cell._train(p, cell._dm(df[m["final_train"]], own, y[m["final_train"]]), n, n_jobs)
    saved = pd.read_parquet(store.paths(GAIN_SRC, ticker, h, year, root)[0])
    pred = bst.predict(cell._dm(df[m["test"]], own), iteration_range=(0, n))
    assert np.allclose(pred, saved["yhat"].to_numpy(), rtol=0, atol=1e-6), f"модель не воспроизводит {GAIN_SRC}: {ticker} h{h} Y{year}"
    raw = bst.get_score(importance_type="total_gain")  # ключи f0…f22 (нет в деревьях — признак не входит в словарь)
    return {"ticker": ticker, "h": h, "year": year, "source": GAIN_SRC, "gain": {c: float(raw.get(f"f{i}", 0.0)) for i, c in enumerate(own)}}
