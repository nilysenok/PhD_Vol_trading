"""Ячейки ступеней К9-Л2 (`st29_stages`): деревья на опоре со связью q (reg:gamma) или c (сдвиг в логарифм).

Панель-вход (`st29_opora.prepare`) уже несёт столбец `bm` — начальное приближение строки (q: ln опоры; c: ln опоры + c(бумага, год строки)); один и тот же на обучении, валидации и прогнозе.
Метка: q — RV цели (обучение и валидация только по строкам RV > 0), c — ln(RV + EPS). Прогноз — всегда в шкале логарифма: `predict(output_margin=True)` (у reg:gamma ответ без output_margin — exp(margin)).
Кривая валидации — средний QLIKE (`cell._qlike` от ln-прогноза) при n ∈ NS. Строки без опоры (NaN) в обучение и валидацию не входят; в прогнозе года Y — все строки года с опорой (и конца декабря 2025 без цели).
Бумага без обучающих строк настройки (`tr` пусто) — «опора без деревьев»: ŷ = bm, мета `no_train`, кривой нет. Окна — `windows.split`; усадка — `st15_cell.assemble`; общий выбор — `pick_multi`.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xgboost as xgb

from models_v2.gl3v.common import data

from . import cell, store, windows
from .consts import CELLS, EPS, FIXED, NS
from .grid import check_params
from .st6_ostatki import residuals
from .st6_pick import pick_multi
from .st7_cell import _dm, _frame
from .st15_cell import assemble
from .st29_stages import ST29, W_U, cols_for, link_of, opora_of

ND = ("tune_train", "tune_val", "final_train", "test")


def setup(full: pd.DataFrame, ticker: str, h: int, year: int, link: str, cols: list) -> SimpleNamespace:
    """Окна и данные бумаги. q: обучение и валидация — строки с опорой, известной целью и RV > 0; c: с опорой и известной целью; test — все строки года с опорой. Пустые va / fin / te — ValueError; пустое tr — допустимо."""
    df = full[full["ticker"] == ticker].reset_index(drop=True)
    rv = df[f"y{h}"].to_numpy(dtype=float)
    y = np.log(rv + EPS)
    m = windows.split(df["date"], df[f"tp{h}"], year, None)
    has = df["opora"].notna().to_numpy()
    pos = rv > 0 if link == "q" else np.ones(len(df), dtype=bool)
    tr, va, fin = (m[k] & has & pos for k in ND[:3])
    te = m["test"] & has
    if not all(x.any() for x in (va, fin, te)):
        raise ValueError(f"пустое окно (строк с опорой и целью нет в валидации / итоге / прогнозе): {ticker} h{h} Y{year}")
    bm = df["bm"].to_numpy(dtype=float)
    return SimpleNamespace(cols=cols, df=df, rv=rv, y=y, lab=rv if link == "q" else y, m=m, tr=tr, va=va, fin=fin, te=te, bm=bm, base=lambda mask: bm[mask], h=h, year=year, link=link)


def _mk(c: SimpleNamespace, mask: np.ndarray, labeled: bool = False) -> xgb.DMatrix:
    return _dm(c.df[mask], c.cols, c.lab[mask] if labeled else None, c.bm[mask])


def train(point: dict, dtr: xgb.DMatrix, rounds: int, n_jobs: int, link: str) -> xgb.Booster:
    """Как `st7_cell._train` (FIXED, точка сетки, base_score = 0), у q — целевая функция reg:gamma."""
    p = {**FIXED, **point, "max_depth": int(point["max_depth"]), "base_score": 0.0, "nthread": n_jobs}
    if link == "q":
        p["objective"] = "reg:gamma"
    return xgb.train(p, dtr, num_boost_round=rounds)


def margin(bst: xgb.Booster, dm: xgb.DMatrix, n: int | None = None) -> np.ndarray:
    """ln прогноза (base_margin + сумма n первых деревьев): в шкале логарифма и у q, и у c."""
    return bst.predict(dm, output_margin=True) if n is None else bst.predict(dm, output_margin=True, iteration_range=(0, n))


def final_fit(c: SimpleNamespace, p: dict, n: int, n_jobs: int) -> tuple:
    """Итоговая модель на final_train: (ln прогноз года Y, s²-обуч)."""
    bst = train(p, _mk(c, c.fin, True), n, n_jobs, c.link)
    return margin(bst, _mk(c, c.te), n), cell._var(c.rv[c.fin], c.y[c.fin], margin(bst, _mk(c, c.fin), n))


def _meta(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, **extra) -> dict:
    return {"stage": stage, "ticker": ticker, "h": h, "year": year, "opora": opora_of(stage), "link": link_of(stage), "n_train_tune": int(c.tr.sum()), "n_val": int(c.va.sum()),
            "n_train_final": int(c.fin.sum()), "n_test": int(c.te.sum()), "n_test_no_target": int((c.te & np.isnan(c.rv)).sum()), "n_no_opora_train": int((c.m["final_train"] & ~c.fin).sum()),
            "s2_tr": s2_tr, "s2_val": s2_val, "n_features": len(c.cols), "cols": list(c.cols), "n_jobs": n_jobs, "seconds": round(time.time() - t0, 2), **extra}


def zero_cell(full, stage: str, ticker: str, h: int, year: int, n_jobs: int = 1, no_train: bool = False, cols: list | None = None):
    """Опора без деревьев: ŷ = bm (T26s_0 — опора; у ступени с деревьями без обучающих строк — `no_train`, у c с её сдвигом); s²-обуч — остатки bm на final_train, s²-вал — на валидации."""
    t0 = time.time()
    c = setup(full, ticker, h, year, link_of(stage), cols or [])
    yv = c.bm[c.va]
    s2_tr, s2_val = cell._var(c.rv[c.fin], c.y[c.fin], c.bm[c.fin]), cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=None, n_estimators=0, params=None, no_train=bool(no_train), qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, c.bm[c.te], s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def tune_cell(full, stage: str, ticker: str, h: int, year: int, cols: list, grid: list, n_jobs: int = 1, ns=NS, _test: bool = False):
    """T26sz12_5: кривая валидации по n ∈ NS и точкам сетки, итоговая модель в лучшей точке; нет обучающих строк настройки — опора без деревьев."""
    t0 = time.time()
    for p in grid:
        check_params(p, None if _test else max(ns))
    c = setup(full, ticker, h, year, link_of(stage), cols)
    if not c.tr.any():
        return zero_cell(full, stage, ticker, h, year, n_jobs, True, cols)
    dtr, dva = _mk(c, c.tr, True), _mk(c, c.va)
    curve, val_hat = [], {}
    for i, p in enumerate(grid):
        bst = train(p, dtr, max(ns), n_jobs, c.link)
        for n in ns:
            val_hat[(i, n)] = margin(bst, dva, n)
            curve.append((i, n, cell._qlike(c.rv[c.va], val_hat[(i, n)])))
    bi, bn, bq = min(curve, key=lambda r: (r[2], r[0], r[1]))
    check_params(grid[bi], None if _test else bn)
    yhat, s2_tr = final_fit(c, grid[bi], bn, n_jobs)
    yv = val_hat[(bi, bn)]
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=bi, n_estimators=bn, params=grid[bi], no_train=False, qlike_val_best=bq, qlike_val=[[int(i), int(n), q] for i, n, q in curve])
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def final_cell(full, stage: str, ticker: str, h: int, year: int, cols: list, grid: list, pt: int, n: int, n_jobs: int = 1, _test: bool = False):
    """Итоговая модель бумаги в точке (pt, n); s²-вал и остатки — модель настройки (без года Y−1) с той же точкой и опорой."""
    t0 = time.time()
    check_params(grid[pt], None if _test else n)
    c = setup(full, ticker, h, year, link_of(stage), cols)
    yhat, s2_tr = final_fit(c, grid[pt], n, n_jobs)
    yv = margin(train(grid[pt], _mk(c, c.tr, True), n, n_jobs, c.link), _mk(c, c.va), n)
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=pt, n_estimators=n, params=grid[pt], no_train=False, common=True, source=ST29[stage]["source"],
                 qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def load_per_year(source: str, h: int, year: int, grid: list, root=CELLS) -> dict:
    """{якорь: {"curves": {бумага: кривая}, "n_val": строк}} по ячейкам источника якорей 2017…year; ячейки `no_train` (кривой нет) в выбор не входят."""
    out = {}
    for a in range(2017, year + 1):
        curves, n_val = {}, 0
        for t in data.TICKERS:
            meta = json.loads(store.paths(source, t, h, a, root)[1].read_text())
            assert (meta["stage"], meta["ticker"], meta["h"], meta["year"]) == (source, t, h, a), f"чужая ячейка {source} {t} {h} {a}"
            if meta.get("no_train"):
                continue
            assert meta["params"] == grid[meta["point"]], f"сетка источника иная: {source} {t} {h} {a}"
            curves[t] = meta["qlike_val"]
            n_val += int(meta["n_val"])
        out[a] = {"curves": curves, "n_val": n_val}
    return out


def tree_parts(full, stage: str, ticker: str, h: int, year: int, all_cols: list, root=CELLS) -> SimpleNamespace:
    """Опора (bm) и ŷ деревьев источника на final_train, строках года и валидации: деревья переобучены в точке json источника; у источника `no_train` деревьев нет (t = bm)."""
    src = ST29[stage]["source"]
    sm = json.loads(store.paths(src, ticker, h, year, root)[1].read_text())
    c = setup(full, ticker, h, year, link_of(stage), cols_for(src, h, year, all_cols, root))
    if sm.get("no_train"):
        return SimpleNamespace(c=c, sm=sm, h=h, n=0, b_fin=c.bm[c.fin], t_fin=c.bm[c.fin], b_te=c.bm[c.te], t_te=c.bm[c.te], b_va=c.bm[c.va], t_va=c.bm[c.va])
    p, n = sm["params"], int(sm["n_estimators"])
    fin_t, val_t = train(p, _mk(c, c.fin, True), n, 1, c.link), train(p, _mk(c, c.tr, True), n, 1, c.link)
    return SimpleNamespace(c=c, sm=sm, h=h, n=n, b_fin=c.bm[c.fin], t_fin=margin(fin_t, _mk(c, c.fin), n), b_te=c.bm[c.te], t_te=margin(fin_t, _mk(c, c.te), n), b_va=c.bm[c.va],
                           t_va=margin(val_t, _mk(c, c.va), n))


def u_cell(full, stage: str, ticker: str, h: int, year: int, all_cols: list, root=CELLS, w: float = W_U) -> tuple:
    """T26szu25: ŷ = bm + w·(ŷ деревьев − bm) на деревьях источника; (строки, мета, остатки валидации)."""
    t0 = time.time()
    P = tree_parts(full, stage, ticker, h, year, all_cols, root)
    rows, res = assemble(P, w)
    sm = P.sm
    meta = _meta(stage, ticker, h, year, P.c, float(rows["s2_tr"].iloc[0]), float(rows["s2_val"].iloc[0]), t0, 1, w=w, source=ST29[stage]["source"], source_key=sm["key"], point=sm["point"],
                 n_estimators=P.n, params=sm["params"], no_train=bool(sm.get("no_train")))
    return rows, meta, res


def own_cell(full, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS, _test: bool = False):
    """Одна ячейка ступени бумаги (zero / tune / multi): (строки прогноза, мета, остатки валидации); multi — общий выбор по кривым источника якорей 2017…Y."""
    sp = ST29[stage]
    if sp["kind"] == "zero":
        return zero_cell(full, stage, ticker, h, year, n_jobs)
    cols = cols_for(stage, h, year, all_cols, root)
    if sp["kind"] == "tune":
        return tune_cell(full, stage, ticker, h, year, cols, grid, n_jobs)
    c0 = setup(full, ticker, h, year, link_of(stage), cols)
    if not c0.tr.any():
        return zero_cell(full, stage, ticker, h, year, n_jobs, True, cols)
    per_year = load_per_year(sp["source"], h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    out, meta, res = final_cell(full, stage, ticker, h, year, cols, grid, pt, n, n_jobs, _test)
    return out, {**meta, "qlike_val_mean_years": q, "anchors": sorted(per_year), "n_val_by_year": {a: v["n_val"] for a, v in per_year.items()}}, res
