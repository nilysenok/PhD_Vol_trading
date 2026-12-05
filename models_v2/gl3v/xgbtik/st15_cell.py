"""Ячейки ступеней круга 7, лист Л1: Т19у (усадка поправки деревьев к опоре) и Т19о (ансамбль с общей моделью); обе — на основе ячеек `T12_18gp12` (st15_stages.SOURCE).

Т19у: деревья источника (точка, число деревьев, параметры — из json его ячейки) переобучаются на тех же строках и с той же опорой, что в `st14_cell.final_cell`; затем
ŷ = опора + w·(ŷ деревьев − опора) для строк прогноза года, обучающих строк итоговой модели (s²-обуч.) и строк валидации модели без валидационного года (s²-вал., остатки Т2в).
Опора строки — та же, что в источнике (регрессия на final_train и границы v0 final_train для итоговой модели; на tune_train и её границы — для валидации). w = 1 воспроизводит источник
(ŷ, s²-обуч., s²-вал.), w = 0 — справку `T18gp_0`.
Т19о: ln F = (1 − w)·ln F тикера + w·ln F общей модели (`st15_gen`) по (бумага, дата прогноза). Форма F тикера — любая из одиннадцати: в ячейке ŷ' = (1 − w)·ŷ + w·ln F общей, s²' = (1 − w)·s²
(тогда exp(ŷ' + c·s²') = F_тикера(форма)^(1−w)·F_общей^w для всех форм с долей s²). Строка без общей модели остаётся строкой версии по тикерам (ŷ, s² как в источнике). Остатки Т2в: y − ŷ
домножены на √(1 − w), так что s²_в = (1 − w)·s²_в источника (дисперсия ×(1−w)).
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import cell, store
from .consts import CELLS
from .st6_ostatki import paths as ost_paths, residuals
from .st7_cell import _frame, _mk, _train
from .st14_cell import _setup
from .st15_stages import SOURCE, ST15


def shrink(base: np.ndarray, tree: np.ndarray, w: float) -> np.ndarray:
    """ŷ = опора + w·(ŷ деревьев − опора); w = 1 — деревья как есть, w = 0 — одна опора."""
    return base + w * (tree - base)


def blend(rows: pd.DataFrame, gen: pd.DataFrame, w: float) -> tuple:
    """Строки источника (ticker, date, yhat, s2_tr, s2_val, …) и ряд общей модели (ticker, date, lnf) -> (строки ансамбля, маска строк С общей моделью).
    Совпадение — только по точной паре (бумага, дата прогноза): значения общей модели других дат не используются."""
    g = gen[["ticker", "date", "lnf"]].drop_duplicates(["ticker", "date"])
    m = rows[["ticker", "date"]].merge(g, on=["ticker", "date"], how="left")
    lnf = m["lnf"].to_numpy(dtype=float)
    has = np.isfinite(lnf)
    out = rows.copy()
    out["yhat"] = np.where(has, (1.0 - w) * rows["yhat"].to_numpy(dtype=float) + w * np.where(has, lnf, 0.0), rows["yhat"].to_numpy(dtype=float))
    for c in ("s2_tr", "s2_val"):
        out[c] = np.where(has, (1.0 - w) * rows[c].to_numpy(dtype=float), rows[c].to_numpy(dtype=float))
    return out, has


def source_meta(ticker: str, h: int, year: int, root=CELLS) -> dict:
    return json.loads(store.paths(SOURCE, ticker, h, year, root)[1].read_text())


def tree_parts(panel, ticker: str, h: int, year: int, all_cols: list, root=CELLS) -> SimpleNamespace:
    """Опора и ŷ деревьев источника на строках final_train, прогноза и валидации (деревья переобучены в точке источника; ŷ деревьев — вместе с опорой, как у xgboost с base_margin)."""
    sm = source_meta(ticker, h, year, root)
    c = _setup(panel, SOURCE, ticker, h, year, all_cols, root)
    p, n = sm["params"], int(sm["n_estimators"])
    bfin, btr = c.bfin[0], c.btr[0]
    fin_t = _train(p, _mk(c.df, c.fin, c.cols, bfin, c.y), n, 1)
    val_t = _train(p, _mk(c.df, c.tr, c.cols, btr, c.y), n, 1)
    pred = lambda b, mask, bm: b.predict(_mk(c.df, mask, c.cols, bm), iteration_range=(0, n))  # noqa: E731
    return SimpleNamespace(c=c, sm=sm, h=h, n=n, b_fin=bfin(c.fin), t_fin=pred(fin_t, c.fin, bfin), b_te=bfin(c.te), t_te=pred(fin_t, c.te, bfin),
                           b_va=btr(c.va), t_va=pred(val_t, c.va, btr))


def assemble(P: SimpleNamespace, w: float) -> tuple:
    """(строки прогноза, остатки валидации) при усадке w: s²-обуч. по final_train, s²-вал. и остатки — по валидации модели без валидационного года."""
    c = P.c
    yf, yte, yva = shrink(P.b_fin, P.t_fin, w), shrink(P.b_te, P.t_te, w), shrink(P.b_va, P.t_va, w)
    s2_tr, s2_val = cell._var(c.rv[c.fin], c.y[c.fin], yf), cell._var(c.rv[c.va], c.y[c.va], yva)
    return _frame(c.df, c.te, P.h, c.rv, c.y, yte, s2_tr, s2_val), residuals(c.df, P.h, c.va, yva, c.rv, c.y)


def u_cell(panel, stage: str, ticker: str, h: int, year: int, all_cols: list, root=CELLS) -> tuple:
    """Ячейка Т19у: (строки, мета, остатки валидации)."""
    t0, w = time.time(), ST15[stage]["w"]
    P = tree_parts(panel, ticker, h, year, all_cols, root)
    rows, res = assemble(P, w)
    sm = P.sm
    meta = {"stage": stage, "ticker": ticker, "h": h, "year": year, "w": w, "source": SOURCE, "source_key": sm["key"], "point": sm["point"], "n_estimators": P.n, "params": sm["params"],
            "n_train_final": sm["n_train_final"], "n_val": sm["n_val"], "n_test": sm["n_test"], "s2_tr": float(rows["s2_tr"].iloc[0]), "s2_val": float(rows["s2_val"].iloc[0]),
            "n_jobs": 1, "seconds": round(time.time() - t0, 2)}
    return rows, meta, res


def o_cell(stage: str, ticker: str, h: int, year: int, gen: pd.DataFrame, root=CELLS) -> tuple:
    """Ячейка Т19о: (строки, мета, остатки валидации); строки и остатки источника читаются из его ячейки и файла остатков."""
    t0, w = time.time(), ST15[stage]["w"]
    sm = source_meta(ticker, h, year, root)
    src = pd.read_parquet(store.paths(SOURCE, ticker, h, year, root)[0])
    rows, has = blend(src, gen, w)
    res = pd.read_parquet(ost_paths(SOURCE, ticker, h, year, root)[0])
    res["yhat"] = res["y"] - np.sqrt(1.0 - w) * (res["y"] - res["yhat"])
    dev = (pd.to_datetime(src["tdate"]) <= pd.Timestamp("2021-12-31")).to_numpy()
    meta = {"stage": stage, "ticker": ticker, "h": h, "year": year, "w": w, "source": SOURCE, "source_key": sm["key"], "n_test": int(len(rows)), "n_no_gen": int((~has).sum()),
            "n_no_gen_dev": int((~has & dev).sum()), "n_dev": int(dev.sum()), "s2_tr": sm["s2_tr"] * (1.0 - w), "s2_val": sm["s2_val"] * (1.0 - w), "n_jobs": 1,
            "seconds": round(time.time() - t0, 2)}
    return rows, meta, res
