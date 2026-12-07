"""Производные ступени К11-Л2 (`T28ov{u}`, `T28ob{u}`): доля поправки деревьев u ∈ {25, 50, 75, 100} % и запрет поправки на выходных — из ГОТОВЫХ деревьев (выбор точки и числа деревьев не повторяется).

ŷ = опора + (u/100)·(деревья − опора) в ln; на строках с датой ПРОГНОЗА (`date`, не `tdate`) в субботу или воскресенье (weekday ≥ 5) ŷ = опора — и при u = 100. Записано в виде (1 − w)·опора + w·деревья:
тот же ответ, но при w = 1 — ровно деревья, при w = 0 — ровно опора побитно при любых значениях (форма опора + w·(деревья − опора) на w = 1 не гарантирует последнего разряда).
s²-обуч. — по final_train (ŷ ЭТОЙ доли), s²-вал. и остатки Т2в — по строкам валидации модели без года Y−1 (ŷ ЭТОЙ доли); запрет — на всех трёх наборах строк (в обучении выходных дней нет). Деревья источника переобучаются
в точке его json (как `T19u25`, `T27ou25`: `st29_cell.tree_parts`), для общих деревьев — одна пара моделей (final_train, tune_train) на (опора, h, якорь) для всех 17 бумаг, как в `st29_group.final_group`.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

from . import cell, store
from .consts import CELLS
from .st6_ostatki import residuals
from .st7_cell import _frame
from .st29_cell import _meta, _mk, margin, tree_parts
from .st29_group import boosters, pool, setup_all
from .st35_stages import ST35, family_names


def weekend_mask(dates) -> np.ndarray:
    """True у дат-субботы и воскресенья (weekday ≥ 5)."""
    return np.asarray(pd.DatetimeIndex(np.asarray(dates)).weekday >= 5)


def shrink_ban(base: np.ndarray, tree: np.ndarray, w: float, weekend: np.ndarray) -> np.ndarray:
    """ŷ (ln) = (1 − w)·опора + w·деревья; на выходных — ровно опора."""
    base, tree = np.asarray(base, dtype=float), np.asarray(tree, dtype=float)
    return np.where(weekend, base, (1.0 - w) * base + w * tree)


def assemble(P: SimpleNamespace, u: int, ban: bool = True) -> tuple:
    """(строки прогноза, остатки валидации, число строк прогноза-выходных) для доли u % по частям `tree_parts`."""
    c, w = P.c, u / 100.0
    wk = lambda mask: weekend_mask(c.df["date"].to_numpy()[mask]) if ban else np.zeros(int(mask.sum()), dtype=bool)  # noqa: E731
    wf, wt, wv = wk(c.fin), wk(c.te), wk(c.va)
    yf, yte, yva = shrink_ban(P.b_fin, P.t_fin, w, wf), shrink_ban(P.b_te, P.t_te, w, wt), shrink_ban(P.b_va, P.t_va, w, wv)
    s2_tr, s2_val = cell._var(c.rv[c.fin], c.y[c.fin], yf), cell._var(c.rv[c.va], c.y[c.va], yva)
    return _frame(c.df, c.te, P.h, c.rv, c.y, yte, s2_tr, s2_val), residuals(c.df, P.h, c.va, yva, c.rv, c.y), int(wt.sum())


def _meta_d(stage: str, ticker: str, h: int, year: int, P: SimpleNamespace, rows: pd.DataFrame, n_wk: int, t0: float) -> dict:
    sp, sm = ST35[stage], P.sm
    return _meta(stage, ticker, h, year, P.c, float(rows["s2_tr"].iloc[0]), float(rows["s2_val"].iloc[0]), t0, 1, u=sp["u"], w=sp["u"] / 100.0, source=sp["source"], source_key=sm.get("key"),
                 point=sm.get("point"), n_estimators=P.n, params=sm.get("params"), no_train=bool(sm.get("no_train")), n_test_weekend=n_wk, weekend_rule="сб/вс по дате прогноза: ŷ = опора")


def own_cells(full, o: str, ticker: str, h: int, year: int, all_cols: list, root=CELLS, ban: bool = True) -> dict:
    """{ступень T28ob{u}: (строки, мета, остатки)} для бумаги: деревья своей бумаги переобучены один раз, доли — пересчёт."""
    t0, stages = time.time(), family_names(o, "b")
    P = tree_parts(full, stages[0], ticker, h, year, all_cols, root)
    out = {}
    for st in stages:
        rows, res, n_wk = assemble(P, ST35[st]["u"], ban)
        out[st] = (rows, _meta_d(st, ticker, h, year, P, rows, n_wk, t0), res)
    return out


def common_parts(full, o: str, h: int, year: int, all_cols: list, root=CELLS, tickers=None) -> dict:
    """{бумага: части}: общие деревья 17 бумаг переобучены один раз в точке json источника; у источника `no_train` — деревьев нет (t = опора)."""
    src = ST35[family_names(o, "v")[0]]["source"]
    cs = setup_all(full, src, h, year, all_cols, tickers or data.TICKERS, root)
    sms = {t: json.loads(store.paths(src, t, h, year, root)[1].read_text()) for t in cs}
    live = [t for t in cs if not sms[t].get("no_train")]
    if live:
        p, n = sms[live[0]]["params"], int(sms[live[0]]["n_estimators"])
        if any(sms[t]["params"] != p or int(sms[t]["n_estimators"]) != n for t in live):
            raise ValueError(f"{src} h{h} Y{year}: у общих деревьев точка или n разные у бумаг")
        mf, mv = boosters(pool(cs, "fin"), p, {live[0]: n}, 1, "l")[live[0]], boosters(pool(cs, "tr"), p, {live[0]: n}, 1, "l")[live[0]]
    out = {}
    for t, c in cs.items():
        if sms[t].get("no_train"):
            out[t] = SimpleNamespace(c=c, sm=sms[t], h=h, n=0, b_fin=c.bm[c.fin], t_fin=c.bm[c.fin], b_te=c.bm[c.te], t_te=c.bm[c.te], b_va=c.bm[c.va], t_va=c.bm[c.va])
        else:
            out[t] = SimpleNamespace(c=c, sm=sms[t], h=h, n=n, b_fin=c.bm[c.fin], t_fin=margin(mf, _mk(c, c.fin)), b_te=c.bm[c.te], t_te=margin(mf, _mk(c, c.te)), b_va=c.bm[c.va],
                                     t_va=margin(mv, _mk(c, c.va)))
    return out


def common_cells(full, o: str, h: int, year: int, all_cols: list, outs: list, root=CELLS, ban: bool = True, tickers=None) -> dict:
    """{бумага: {ступень T28ov{u}: (строки, мета, остатки)}} для бумаг `outs`."""
    t0, res = time.time(), {}
    parts = common_parts(full, o, h, year, all_cols, root, tickers)
    for t in outs:
        res[t] = {}
        for st in family_names(o, "v"):
            rows, ost, n_wk = assemble(parts[t], ST35[st]["u"], ban)
            res[t][st] = (rows, _meta_d(st, t, h, year, parts[t], rows, n_wk, t0), ost)
    return res
