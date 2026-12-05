"""Ячейки листа Л6 круга 7: Т20в — деревья бумаги учатся на своих строках (вес 1) и строках остальных бумаг пула (вес ω). Основа — `st14_cell` ступени T18gp12_5.

Пул — все бумаги `cs` (17). У каждой бумаги — свои опора (МНК на её обучающих строках, пол, границы v0) и свои окна `windows.split`: в обучение попадают строки бумаги j только с датой цели
раньше первого дня прогнозного года модели (настройка: года Y−1, итог: года Y) — чужое будущее и чужой валидационный год в обучение не попадают. base_margin строки — опора ЕЁ бумаги, признаки не
нормируются. ω = 1: одна модель на (h, якорь) для всех бумаг (`boosters`: модель на каждое различное число деревьев), ω = 0,1: своя модель у каждой бумаги.
Кривая валидации бумаги — QLIKE её строк года Y−1 на n ∈ NS (iteration_range, как в `st14_cell.tune_cell`); T12: общий n по кривым якорей 2017…Y (`pick_multi`), s²-вал и остатки — модель
настройки без года Y−1 с тем же n. s²-обуч, s²-вал, остатки — по строкам СВОЕЙ бумаги. Компоненты опоры считаются один раз по всей панели (`st12_har.components`) и передаются в `setup_all`.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xgboost as xgb

from . import cell, windows
from .consts import CELLS, EPS, NS
from .grid import check_params
from .st6_ostatki import residuals
from .st6_pick import pick_multi
from .st7_cell import _frame, _mk, _train, load_per_year
from .st14_cell import _base, _meta14
from .st14_har import bounds_of
from .st14_stages import ST14, cols_for
from .st20_stages import BASE_STAGE, POINT, ST20, grid_of


def setup_all(panel: pd.DataFrame, comps: pd.DataFrame, h: int, year: int, all_cols: list, tickers, root=CELLS) -> dict:
    """{бумага: SimpleNamespace как у `st14_cell._setup` ступени T18gp12_5} для (h, якорь); comps = `components(panel)`. Окно бумаги пустое — ValueError."""
    cols, sp, out = cols_for(BASE_STAGE, h, year, all_cols, root), ST14[BASE_STAGE], {}
    for t in tickers:
        df = panel[panel["ticker"] == t].join(comps)
        df = df[df[f"y{h}"].notna()].reset_index(drop=True)
        rv = df[f"y{h}"].to_numpy(dtype=float)
        y = np.log(rv + EPS)
        m = windows.split(df["date"], df[f"tp{h}"], year, None)
        if not all(m[k].any() for k in ("tune_train", "tune_val", "final_train", "test")):
            raise ValueError(f"пустое окно: {t} h{h} Y{year}")
        tr, va, fin, te = m["tune_train"], m["tune_val"], m["final_train"], m["test"]
        bd_tr, bd_fin = bounds_of(df[tr]), bounds_of(df[fin])
        out[t] = SimpleNamespace(sp=sp, cols=cols, df=df, rv=rv, y=y, m=m, tr=tr, va=va, fin=fin, te=te, bd=(bd_tr, bd_fin),
                                 btr=_base(df, y, tr, sp["var"], bd_tr), bfin=_base(df, y, fin, sp["var"], bd_fin))
    return out


def pool(cs: dict, which: str) -> SimpleNamespace:
    """Строки обучения всех бумаг пула: which = "tr" (настройка, маска tune_train и опора по tune_train) или "fin" (итог, final_train); owner — номер бумаги в `cs`."""
    xs, ys, bs, ow = [], [], [], []
    for k, c in enumerate(cs.values()):
        mask, base = (c.tr, c.btr[0]) if which == "tr" else (c.fin, c.bfin[0])
        xs.append(c.df.loc[mask, c.cols].to_numpy(dtype=np.float32))
        ys.append(c.y[mask])
        bs.append(np.asarray(base(mask), dtype=float))
        ow.append(np.full(int(mask.sum()), k))
    return SimpleNamespace(X=np.vstack(xs), y=np.concatenate(ys), bm=np.concatenate(bs), owner=np.concatenate(ow))


def weights(P: SimpleNamespace, own: int, omega: float) -> np.ndarray:
    """Вес строки: 1 у строк бумаги номер own, ω у остальных."""
    return np.where(P.owner == own, 1.0, omega)


def boosters(P: SimpleNamespace, order: list, omega: float, point: dict, rounds: dict, n_jobs: int) -> dict:
    """{бумага: модель с rounds[бумага] деревьями}: ω = 1 — одна модель на каждое различное число деревьев (общая для бумаг); ω < 1 — своя модель бумаги."""
    out, cache = {}, {}
    for t, r in rounds.items():
        k = (r,) if omega == 1.0 else (t, r)
        if k not in cache:
            d = xgb.DMatrix(P.X, label=P.y, base_margin=P.bm, weight=weights(P, order.index(t), omega), missing=np.nan)
            cache[k] = _train(point, d, r, n_jobs)
        out[t] = cache[k]
    return out


def _meta20(stage, t, h, year, c, s2_tr, s2_val, t0, n_jobs, cs, Ptr, Pfin, **extra) -> dict:
    return _meta14(stage, t, h, year, c, s2_tr, s2_val, t0, n_jobs, point=0, omega=ST20[stage]["omega"], setka_point=POINT, n_pool_tickers=len(cs), n_pool_tune=int(len(Ptr.y)),
                   n_pool_final=int(len(Pfin.y)), n_own_tune=int(c.tr.sum()), n_own_final=int(c.fin.sum()), **extra)


def tune_group(cs: dict, stage: str, h: int, year: int, point: dict, outs: list, n_jobs: int = 1, ns=NS, _test: bool = False) -> dict:
    """T20vX_5: {бумага из outs: (строки прогноза, мета, остатки валидации)}; n выбран по кривой СВОЕЙ бумаги."""
    t0, om, order = time.time(), ST20[stage]["omega"], list(cs)
    check_params(point, None if _test else max(ns))
    Ptr, Pfin = pool(cs, "tr"), pool(cs, "fin")
    mt = boosters(Ptr, order, om, point, {t: max(ns) for t in outs}, n_jobs)
    curve, hat, best = {}, {}, {}
    for t in outs:
        c = cs[t]
        dva = _mk(c.df, c.va, c.cols, c.btr[0])
        hat[t] = {n: mt[t].predict(dva, iteration_range=(0, n)) for n in ns}
        curve[t] = [(0, n, cell._qlike(c.rv[c.va], hat[t][n])) for n in ns]
        best[t] = min(curve[t], key=lambda r: (r[2], r[0], r[1]))
        check_params(point, None if _test else best[t][1])
    mf = boosters(Pfin, order, om, point, {t: best[t][1] for t in outs}, n_jobs)
    res = {}
    for t in outs:
        c, (_, bn, bq) = cs[t], best[t]
        yhat = mf[t].predict(_mk(c.df, c.te, c.cols, c.bfin[0]))
        s2_tr = cell._var(c.rv[c.fin], c.y[c.fin], mf[t].predict(_mk(c.df, c.fin, c.cols, c.bfin[0])))
        yv = hat[t][bn]
        s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
        meta = _meta20(stage, t, h, year, c, s2_tr, s2_val, t0, n_jobs, cs, Ptr, Pfin, n_estimators=bn, params=point, qlike_val_best=bq, qlike_val=[[int(i), int(n), q] for i, n, q in curve[t]])
        res[t] = (_frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y))
    return res


def final_group(cs: dict, stage: str, h: int, year: int, grid: list, outs: list, n_jobs: int = 1, root=CELLS, _test: bool = False) -> dict:
    """T12_20vX: общий n по кривым источника якорей 2017…Y; итоговая модель (final_train) и модель без года Y−1 (tune_train) с тем же n."""
    t0, sp, order = time.time(), ST20[stage], list(cs)
    per_year = load_per_year(sp["source"], h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    check_params(grid[pt], None if _test else n)
    Ptr, Pfin = pool(cs, "tr"), pool(cs, "fin")
    mf = boosters(Pfin, order, sp["omega"], grid[pt], {t: n for t in outs}, n_jobs)
    mv = boosters(Ptr, order, sp["omega"], grid[pt], {t: n for t in outs}, n_jobs)
    res = {}
    for t in outs:
        c = cs[t]
        yhat = mf[t].predict(_mk(c.df, c.te, c.cols, c.bfin[0]))
        s2_tr = cell._var(c.rv[c.fin], c.y[c.fin], mf[t].predict(_mk(c.df, c.fin, c.cols, c.bfin[0])))
        yv = mv[t].predict(_mk(c.df, c.va, c.cols, c.btr[0]))
        s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
        meta = _meta20(stage, t, h, year, c, s2_tr, s2_val, t0, n_jobs, cs, Ptr, Pfin, n_estimators=n, params=grid[pt], common=True, source=sp["source"], qlike_val_best=cell._qlike(c.rv[c.va], yv),
                       qlike_val_mean_years=q, anchors=sorted(per_year), n_val_by_year={a: v["n_val"] for a, v in per_year.items()})
        res[t] = (_frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y))
    return res


def run_group(cs: dict, stage: str, h: int, year: int, t5: list, outs: list, n_jobs: int = 1, root=CELLS, _test: bool = False) -> dict:
    """Ячейки ступени листа Л6 для бумаг outs: {бумага: (строки, мета, остатки)}; cs — пул всех бумаг (`setup_all`)."""
    grid = grid_of(t5)
    if ST20[stage]["kind"] == "tune":
        return tune_group(cs, stage, h, year, grid[0], outs, n_jobs, NS, _test)
    return final_group(cs, stage, h, year, grid, outs, n_jobs, root, _test)
