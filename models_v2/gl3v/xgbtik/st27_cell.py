"""Ячейки ступеней К8-Л3 (`st27_stages`): деревья на новой опоре — ряде `st25_ryad.load_opora` (одна на обучении, валидации и прогнозе).

base_margin каждой строки — `opora` её (бумага, дата), без регрессии внутри ячейки; деревья учатся на исходной ln(RV + EPS), base_score = 0 (как `st14_cell`). Строки без опоры (NaN) в обучение и
валидацию не входят; в прогнозе года Y участвуют все строки года с опорой — и строки конца декабря 2025 с ещё не закрытой целью (rv, y, tdate — пусты; прообразы их отбрасывали через `y{h}` notna).
Окна — `windows.split` (по датам цели, пустая цель в обучение и валидацию не попадает). Остальное вызывается из прежних файлов: `st7_cell._mk/_train/_final/_frame`, `st15_cell.assemble` (усадка w),
`st20_cell.pool/boosters` (общие деревья), `pick_multi` по кривым якорей. Панель-вход (`prepare`) — матрица + w0, m0 (`st12_har.components`) + j0…j12 (`st25_k14.j_components`) + `opora`.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import cell, st25_k14, windows
from .consts import CELLS, EPS, NS
from .grid import check_params
from .st6_ostatki import residuals
from .st6_pick import pick_multi
from .st7_cell import _final, _frame, _mk, _train, load_per_year
from .st12_har import components
from .st15_cell import assemble
from .st20_cell import boosters, pool
from .st20_stages import grid_of
from .st25_ryad import load_opora
from .st27_stages import ST27, W_U, cols_for, variant_of

ND = ("tune_train", "tune_val", "final_train", "test")


def base_comps(panel: pd.DataFrame) -> pd.DataFrame:
    """w0, m0 и j0, j5, j6, j8, j10, j12 по ВСЕЙ панели (по бумагам, до любой обрезки); индекс — как у панели. Панель обязана быть отсортирована по (бумага, дата)."""
    if not panel.sort_values(["ticker", "date"], kind="stable").index.equals(panel.index):
        raise ValueError("панель не отсортирована по (бумага, дата)")
    return pd.concat([components(panel)[["w0", "m0"]], st25_k14.j_components(panel)], axis=1)


def prepare(panel: pd.DataFrame, comps: pd.DataFrame, variant: str, h: int, root=None) -> pd.DataFrame:
    """Панель с компонентами и столбцом `opora` ряда (variant, h) по ключу (бумага, дата); ключа нет в ряду или дубль — ValueError. Порядок строк — как в панели."""
    op = load_opora(variant, h) if root is None else load_opora(variant, h, root)
    if op.duplicated(["ticker", "date"]).any():
        raise ValueError("дубли ключа в ряду опоры")
    df = panel.join(comps).merge(op[["ticker", "date", "opora"]], on=["ticker", "date"], how="left", indicator=True)
    if (df.pop("_merge") != "both").any():
        raise ValueError("строки панели без пары в ряду опоры")
    return df


def setup(full: pd.DataFrame, ticker: str, h: int, year: int, cols: list, need_tr: bool = True) -> SimpleNamespace:
    """Окна и данные бумаги: строки с опорой; обучение и валидация — ещё и с известной целью; test — все строки года Y с опорой (цель может быть пуста).

    need_tr = False (T25x_0 и общие деревья): у бумаги может не быть обучающих строк модели настройки (опоры нет у её ранних строк, якорь 2017 у h22 IRAO, MTSS) — для опоры без деревьев
    они не нужны, а в пуле общих деревьев бумага просто не даёт строк. Своя модель бумаги (need_tr = True) без обучающих строк не строится — ValueError (вопрос дирижёру: `HOD_L3.md`)."""
    df = full[full["ticker"] == ticker].reset_index(drop=True)
    rv = df[f"y{h}"].to_numpy(dtype=float)
    y = np.log(rv + EPS)
    m = windows.split(df["date"], df[f"tp{h}"], year, None)
    has = df["opora"].notna().to_numpy()
    tr, va, fin, te = (m[k] & has for k in ND)
    if not all(x.any() for x in (va, fin, te) + ((tr,) if need_tr else ())):
        raise ValueError(f"пустое окно (строк с опорой и целью нет в обучении настройки / валидации / итоге / прогнозе): {ticker} h{h} Y{year}")
    bm = df["opora"].to_numpy(dtype=float)
    return SimpleNamespace(cols=cols, df=df, rv=rv, y=y, m=m, tr=tr, va=va, fin=fin, te=te, bm=bm, base=lambda mask: bm[mask], h=h, year=year,
                           btr=(lambda mask: bm[mask],), bfin=(lambda mask: bm[mask],))


def _meta27(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, **extra) -> dict:
    return {"stage": stage, "ticker": ticker, "h": h, "year": year, "variant": variant_of(stage), "n_train_tune": int(c.tr.sum()), "n_val": int(c.va.sum()), "n_train_final": int(c.fin.sum()),
            "n_test": int(c.te.sum()), "n_test_no_target": int((c.te & np.isnan(c.rv)).sum()), "n_no_opora_train": int((c.m["final_train"] & ~c.fin).sum()), "s2_tr": s2_tr, "s2_val": s2_val,
            "n_features": len(c.cols), "cols": list(c.cols), "n_jobs": n_jobs, "seconds": round(time.time() - t0, 2), **extra}


def zero_cell(full, stage: str, ticker: str, h: int, year: int, n_jobs: int = 1):
    """T25x_0: ŷ = опора строк года (побитно); s²-обуч — остатки опоры на final_train, s²-вал — на валидации."""
    t0 = time.time()
    c = setup(full, ticker, h, year, [], False)
    yhat, yv = c.bm[c.te], c.bm[c.va]
    s2_tr, s2_val = cell._var(c.rv[c.fin], c.y[c.fin], c.bm[c.fin]), cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta27(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=None, n_estimators=0, params=None, qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def tune_cell(full, stage: str, ticker: str, h: int, year: int, cols: list, grid: list, n_jobs: int = 1, ns=NS, _test: bool = False):
    """T25x12_5: кривая валидации по n ∈ NS по точкам сетки (опора валидации — тот же ряд), итоговая модель в лучшей точке."""
    t0 = time.time()
    for p in grid:
        check_params(p, None if _test else max(ns))
    c = setup(full, ticker, h, year, cols)
    dtr, dva = _mk(c.df, c.tr, c.cols, c.base, c.y), _mk(c.df, c.va, c.cols, c.base)
    curve, val_hat = [], {}
    for i, p in enumerate(grid):
        bst = _train(p, dtr, max(ns), n_jobs)
        for n in ns:
            val_hat[(i, n)] = bst.predict(dva, iteration_range=(0, n))
            curve.append((i, n, cell._qlike(c.rv[c.va], val_hat[(i, n)])))
    bi, bn, bq = min(curve, key=lambda r: (r[2], r[0], r[1]))
    check_params(grid[bi], None if _test else bn)
    yhat, s2_tr = _final(c.df, c.cols, c.rv, c.y, c.fin, c.te, c.base, grid[bi], bn, n_jobs)
    yv = val_hat[(bi, bn)]
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta27(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=bi, n_estimators=bn, params=grid[bi], qlike_val_best=bq, qlike_val=[[int(i), int(n), q] for i, n, q in curve])
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def final_cell(full, stage: str, ticker: str, h: int, year: int, cols: list, grid: list, pt: int, n: int, n_jobs: int = 1, _test: bool = False):
    """Итоговая модель бумаги в точке (pt, n); s²-вал и остатки — модель настройки (без года Y−1) с той же точкой и опорой."""
    t0 = time.time()
    check_params(grid[pt], None if _test else n)
    c = setup(full, ticker, h, year, cols)
    yhat, s2_tr = _final(c.df, c.cols, c.rv, c.y, c.fin, c.te, c.base, grid[pt], n, n_jobs)
    yv = _train(grid[pt], _mk(c.df, c.tr, c.cols, c.base, c.y), n, n_jobs).predict(_mk(c.df, c.va, c.cols, c.base), iteration_range=(0, n))
    s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
    meta = _meta27(stage, ticker, h, year, c, s2_tr, s2_val, t0, n_jobs, point=pt, n_estimators=n, params=grid[pt], common=True, source=ST27[stage]["source"], qlike_val_best=cell._qlike(c.rv[c.va], yv))
    return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)


def own_cell(full, stage: str, ticker: str, h: int, year: int, all_cols: list, grid: list, n_jobs: int = 1, root=CELLS, _test: bool = False):
    """Одна ячейка ступени бумаги (zero / tune / multi): (строки прогноза, мета, остатки валидации); multi — общий выбор по кривым источника якорей 2017…Y."""
    sp = ST27[stage]
    if sp["kind"] == "zero":
        return zero_cell(full, stage, ticker, h, year, n_jobs)
    cols = cols_for(stage, h, year, all_cols, root)
    if sp["kind"] == "tune":
        return tune_cell(full, stage, ticker, h, year, cols, grid, n_jobs)
    per_year = load_per_year(sp["source"], h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    out, meta, res = final_cell(full, stage, ticker, h, year, cols, grid, pt, n, n_jobs, _test)
    return out, {**meta, "qlike_val_mean_years": q, "anchors": sorted(per_year), "n_val_by_year": {a: v["n_val"] for a, v in per_year.items()}}, res


def setup_all(full: pd.DataFrame, stage: str, h: int, year: int, all_cols: list, tickers, root=CELLS) -> dict:
    """{бумага: setup} пула 17 бумаг для общих деревьев (окна и опора — каждой бумаги)."""
    cols = cols_for(stage, h, year, all_cols, root)
    return {t: setup(full, t, h, year, cols, False) for t in tickers}


def _meta_g(stage, t, h, year, c, s2_tr, s2_val, t0, n_jobs, cs, Ptr, Pfin, **extra) -> dict:
    return _meta27(stage, t, h, year, c, s2_tr, s2_val, t0, n_jobs, omega=1.0, n_pool_tickers=len(cs), n_pool_tune=int(len(Ptr.y)), n_pool_final=int(len(Pfin.y)), **extra)


def tune_group(cs: dict, stage: str, h: int, year: int, point: dict, outs: list, n_jobs: int = 1, ns=NS, _test: bool = False) -> dict:
    """T25xv100_5: одна модель на все бумаги (ω = 1); n выбран по кривой СВОЕЙ бумаги."""
    t0, order = time.time(), list(cs)
    check_params(point, None if _test else max(ns))
    Ptr, Pfin = pool(cs, "tr"), pool(cs, "fin")
    mt = boosters(Ptr, order, 1.0, point, {t: max(ns) for t in outs}, n_jobs)
    curve, hat, best = {}, {}, {}
    for t in outs:
        c = cs[t]
        dva = _mk(c.df, c.va, c.cols, c.base)
        hat[t] = {n: mt[t].predict(dva, iteration_range=(0, n)) for n in ns}
        curve[t] = [(0, n, cell._qlike(c.rv[c.va], hat[t][n])) for n in ns]
        best[t] = min(curve[t], key=lambda r: (r[2], r[0], r[1]))
        check_params(point, None if _test else best[t][1])
    mf = boosters(Pfin, order, 1.0, point, {t: best[t][1] for t in outs}, n_jobs)
    res = {}
    for t in outs:
        c, (_, bn, bq) = cs[t], best[t]
        yhat = mf[t].predict(_mk(c.df, c.te, c.cols, c.base))
        s2_tr = cell._var(c.rv[c.fin], c.y[c.fin], mf[t].predict(_mk(c.df, c.fin, c.cols, c.base)))
        yv, s2_val = hat[t][bn], cell._var(c.rv[c.va], c.y[c.va], hat[t][bn])
        meta = _meta_g(stage, t, h, year, c, s2_tr, s2_val, t0, n_jobs, cs, Ptr, Pfin, point=0, n_estimators=bn, params=point, qlike_val_best=bq, qlike_val=[[int(i), int(n), q] for i, n, q in curve[t]])
        res[t] = (_frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y))
    return res


def final_group(cs: dict, stage: str, h: int, year: int, grid: list, outs: list, n_jobs: int = 1, root=CELLS, _test: bool = False) -> dict:
    """T12_25xv100: общий n по кривым источника якорей 2017…Y; итоговая модель (final_train) и модель без года Y−1 (tune_train) с тем же n."""
    t0, src, order = time.time(), ST27[stage]["source"], list(cs)
    per_year = load_per_year(src, h, year, grid, root)
    pt, n, q = pick_multi(per_year)
    check_params(grid[pt], None if _test else n)
    Ptr, Pfin = pool(cs, "tr"), pool(cs, "fin")
    mf = boosters(Pfin, order, 1.0, grid[pt], {t: n for t in outs}, n_jobs)
    mv = boosters(Ptr, order, 1.0, grid[pt], {t: n for t in outs}, n_jobs)
    res = {}
    for t in outs:
        c = cs[t]
        yhat = mf[t].predict(_mk(c.df, c.te, c.cols, c.base))
        s2_tr = cell._var(c.rv[c.fin], c.y[c.fin], mf[t].predict(_mk(c.df, c.fin, c.cols, c.base)))
        yv = mv[t].predict(_mk(c.df, c.va, c.cols, c.base))
        s2_val = cell._var(c.rv[c.va], c.y[c.va], yv)
        meta = _meta_g(stage, t, h, year, c, s2_tr, s2_val, t0, n_jobs, cs, Ptr, Pfin, n_estimators=n, point=0, params=grid[pt], common=True, source=src, qlike_val_best=cell._qlike(c.rv[c.va], yv),
                       qlike_val_mean_years=q, anchors=sorted(per_year), n_val_by_year={a: v["n_val"] for a, v in per_year.items()})
        res[t] = (_frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y))
    return res


def run_group(cs: dict, stage: str, h: int, year: int, t5: list, outs: list, n_jobs: int = 1, root=CELLS, _test: bool = False) -> dict:
    grid = grid_of(t5)
    if ST27[stage]["kind"] == "gtune":
        return tune_group(cs, stage, h, year, grid[0], outs, n_jobs, NS, _test)
    return final_group(cs, stage, h, year, grid, outs, n_jobs, root, _test)


def tree_parts(full, stage: str, ticker: str, h: int, year: int, all_cols: list, root=CELLS) -> SimpleNamespace:
    """Опора и ŷ деревьев источника (T12_25x12) на final_train, строках года и валидации: деревья переобучены в точке json источника с той же опорой (форма для `st15_cell.assemble`)."""
    from . import store
    src = ST27[stage]["source"]
    sm = json.loads(store.paths(src, ticker, h, year, root)[1].read_text())
    c = setup(full, ticker, h, year, cols_for(src, h, year, all_cols, root))
    p, n = sm["params"], int(sm["n_estimators"])
    fin_t, val_t = _train(p, _mk(c.df, c.fin, c.cols, c.base, c.y), n, 1), _train(p, _mk(c.df, c.tr, c.cols, c.base, c.y), n, 1)
    pred = lambda b, mask: b.predict(_mk(c.df, mask, c.cols, c.base), iteration_range=(0, n))  # noqa: E731
    return SimpleNamespace(c=c, sm=sm, h=h, n=n, b_fin=c.bm[c.fin], t_fin=pred(fin_t, c.fin), b_te=c.bm[c.te], t_te=pred(fin_t, c.te), b_va=c.bm[c.va], t_va=pred(val_t, c.va))


def u_cell(full, stage: str, ticker: str, h: int, year: int, all_cols: list, root=CELLS, w: float = W_U) -> tuple:
    """T25xu25: ŷ = опора + w·(ŷ деревьев − опора) на деревьях источника; (строки, мета, остатки валидации)."""
    t0 = time.time()
    P = tree_parts(full, stage, ticker, h, year, all_cols, root)
    rows, res = assemble(P, w)
    sm = P.sm
    meta = _meta27(stage, ticker, h, year, P.c, float(rows["s2_tr"].iloc[0]), float(rows["s2_val"].iloc[0]), t0, 1, w=w, source=ST27[stage]["source"], source_key=sm["key"], point=sm["point"],
                   n_estimators=P.n, params=sm["params"])
    return rows, meta, res
