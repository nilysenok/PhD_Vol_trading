"""Общие деревья 17 бумаг К9-Л2 (T26szv100_5 → T12_26szv100): одна модель на (h, якорь, связь), ω = 1, точка 32 сетки Т5; пул — строки обучения всех бумаг (маски `st29_cell.setup`).

Как `st20_cell` / `st27_cell` (tune_group, final_group), но метка и целевая функция — по связи (`st29_cell.train`, `margin`). n выбран по кривой СВОЕЙ бумаги (tune) или по кривым якорей 2017…Y (final).
Бумага без обучающих строк настройки в пул строк не даёт; её кривая считается по общей модели (как у st27).
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import xgboost as xgb

from . import cell
from .consts import CELLS, NS
from .grid import check_params
from .st6_ostatki import residuals
from .st6_pick import pick_multi
from .st7_cell import _frame
from .st20_stages import grid_of
from .st29_cell import _meta, _mk, load_per_year, margin, setup, train
from .st29_stages import ST29, cols_for, link_of


def setup_all(full, stage: str, h: int, year: int, all_cols: list, tickers, root=CELLS) -> dict:
    """{бумага: setup} пула 17 бумаг (окна и bm — каждой бумаги)."""
    cols = cols_for(stage, h, year, all_cols, root)
    return {t: setup(full, t, h, year, link_of(stage), cols) for t in tickers}


def pool(cs: dict, which: str) -> SimpleNamespace:
    """Строки обучения всех бумаг: which = "tr" (настройка) или "fin" (итог); X, метка, bm (начальное приближение строки её бумаги), owner."""
    xs, ys, bs, ow = [], [], [], []
    for k, c in enumerate(cs.values()):
        mask = c.tr if which == "tr" else c.fin
        xs.append(c.df.loc[mask, c.cols].to_numpy(dtype=np.float32))
        ys.append(c.lab[mask])
        bs.append(c.bm[mask])
        ow.append(np.full(int(mask.sum()), k))
    return SimpleNamespace(X=np.vstack(xs), y=np.concatenate(ys), bm=np.concatenate(bs), owner=np.concatenate(ow))


def boosters(P: SimpleNamespace, point: dict, rounds: dict, n_jobs: int, link: str) -> dict:
    """{бумага: модель с rounds[бумага] деревьями}: одна модель на каждое различное число деревьев (ω = 1)."""
    out, cache = {}, {}
    for t, r in rounds.items():
        if r not in cache:
            cache[r] = train(point, xgb.DMatrix(P.X, label=P.y, base_margin=P.bm, missing=np.nan), r, n_jobs, link)
        out[t] = cache[r]
    return out


def _meta_g(stage, t, h, year, c, s2_tr, s2_val, t0, n_jobs, cs, Ptr, Pfin, **extra) -> dict:
    return _meta(stage, t, h, year, c, s2_tr, s2_val, t0, n_jobs, omega=1.0, n_pool_tickers=len(cs), n_pool_tune=int(len(Ptr.y)), n_pool_final=int(len(Pfin.y)), **extra)


def tune_group(cs: dict, stage: str, h: int, year: int, point: dict, outs: list, n_jobs: int = 1, ns=NS, _test: bool = False) -> dict:
    """T26szv100_5: одна модель на все бумаги (ω = 1); n выбран по кривой СВОЕЙ бумаги."""
    t0, link = time.time(), link_of(stage)
    check_params(point, None if _test else max(ns))
    Ptr, Pfin = pool(cs, "tr"), pool(cs, "fin")
    mt = boosters(Ptr, point, {t: max(ns) for t in outs}, n_jobs, link)
    curve, hat, best = {}, {}, {}
    for t in outs:
        c = cs[t]
        dva = _mk(c, c.va)
        hat[t] = {n: margin(mt[t], dva, n) for n in ns}
        curve[t] = [(0, n, cell._qlike(c.rv[c.va], hat[t][n])) for n in ns]
        best[t] = min(curve[t], key=lambda r: (r[2], r[0], r[1]))
        check_params(point, None if _test else best[t][1])
    mf = boosters(Pfin, point, {t: best[t][1] for t in outs}, n_jobs, link)
    res = {}
    for t in outs:
        c, (_, bn, bq) = cs[t], best[t]
        yhat = margin(mf[t], _mk(c, c.te))
        s2_tr = cell._var(c.rv[c.fin], c.y[c.fin], margin(mf[t], _mk(c, c.fin)))
        yv, s2_val = hat[t][bn], cell._var(c.rv[c.va], c.y[c.va], hat[t][bn])
        meta = _meta_g(stage, t, h, year, c, s2_tr, s2_val, t0, n_jobs, cs, Ptr, Pfin, point=0, n_estimators=bn, params=point, no_train=False, qlike_val_best=bq,
                       qlike_val=[[int(i), int(n), q] for i, n, q in curve[t]])
        res[t] = (_frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y))
    return res


def final_group(cs: dict, stage: str, h: int, year: int, grid: list, outs: list, n_jobs: int = 1, root=CELLS, _test: bool = False) -> dict:
    """T12_26szv100: общий n по кривым источника якорей 2017…Y; итоговая модель (final_train) и модель без года Y−1 (tune_train) с тем же n."""
    t0, src, link = time.time(), ST29[stage]["source"], link_of(stage)
    per_year = load_per_year(src, h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    check_params(grid[pt], None if _test else n)
    Ptr, Pfin = pool(cs, "tr"), pool(cs, "fin")
    mf = boosters(Pfin, grid[pt], {t: n for t in outs}, n_jobs, link)
    mv = boosters(Ptr, grid[pt], {t: n for t in outs}, n_jobs, link)
    res = {}
    for t in outs:
        c = cs[t]
        yhat = margin(mf[t], _mk(c, c.te))
        s2_tr = cell._var(c.rv[c.fin], c.y[c.fin], margin(mf[t], _mk(c, c.fin)))
        yv = margin(mv[t], _mk(c, c.va))
        s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
        meta = _meta_g(stage, t, h, year, c, s2_tr, s2_val, t0, n_jobs, cs, Ptr, Pfin, n_estimators=n, point=0, params=grid[pt], no_train=False, common=True, source=src,
                       qlike_val_best=cell._qlike(c.rv[c.va], yv), qlike_val_mean_years=q, anchors=sorted(per_year), n_val_by_year={a: v["n_val"] for a, v in per_year.items()})
        res[t] = (_frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y))
    return res


def run_group(cs: dict, stage: str, h: int, year: int, t5: list, outs: list, n_jobs: int = 1, root=CELLS, _test: bool = False) -> dict:
    grid = grid_of(t5)
    if ST29[stage]["kind"] == "gtune":
        return tune_group(cs, stage, h, year, grid[0], outs, n_jobs, NS, _test)
    return final_group(cs, stage, h, year, grid, outs, n_jobs, root, _test)
