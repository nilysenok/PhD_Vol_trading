"""Обучение GF175 на опоре: три вида (P, O, PO) и вид N (без опоры — гейт известного ответа). Движок версии не правится: `t3.eng.make_split`, `upr8.gbm.lgb_params`, `t3s3.fit.model_year`.

Строки обучения якоря A — `eng.make_split` (esy 2, обучение по цели ≤ 31.12.(A−3), у якоря 2017 — ≤ 31.12.2015). Вид O: цель `ln RV − ln f` (вычитание, см. карточку), строки без опоры вне обучения,
прогноз `exp(ln f + деревья)`. Вид P: 7 столбцов частей HAR-J к 15 входам, строки без опоры остаются (NaN). Независимая охрана `check_train` не доверяет выбору строк `train_rows`.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nh5 import opora, spec
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.upr8 import gbm

CFG = gbm.LCfg(spec.N_TREES, "fit", spec.REFIT, spec.GROUP, spec.SEEDS)


class TrainError(RuntimeError):
    """Обучающая выборка нарушает правило вида или границу якоря."""


class Design:
    """Матрица входов вида, цель и смещение (ln f для O) в порядке строк пар; `ok` — строки с опорой."""

    def __init__(self, Xs: np.ndarray, ylog: np.ndarray, m: pd.DataFrame, view: str):
        if view not in spec.ALL_VIEWS:
            raise ValueError(f"вид {view!r}: допустимы {spec.ALL_VIEWS}")
        self.view, self.ok = view, opora.has_opora(m)
        self.X = np.column_stack([Xs, opora.p_matrix(m)]) if spec.uses_P(view) else Xs
        self.off = opora.ln_f(m) if spec.uses_O(view) else np.zeros(len(ylog))
        self.y = ylog - self.off if spec.uses_O(view) else ylog
        self.m = m


def train_rows(fit: np.ndarray, ok: np.ndarray, view: str) -> np.ndarray:
    """Вид O: только строки с опорой; остальные виды — все строки якоря."""
    return fit[ok[fit]] if spec.uses_O(view) else fit


def check_train(pr: pd.DataFrame, idx: np.ndarray, D: Design, A: int) -> None:
    """Независимо от `train_rows`: пары закрыты к якорю; вид O — у каждой строки опора есть и цель конечна; опора обучающих строк — PIT (t_max, tp_max раньше даты строки)."""
    if not len(idx):
        raise TrainError(f"якорь {A}: пустое обучение")
    if pr.loc[idx, "tp"].max() > pd.Timestamp(A - 1, 12, 31):
        raise TrainError(f"якорь {A}: обучающая пара с t⁺ позже 31.12.{A - 1}")
    if spec.uses_O(D.view) and not (D.ok[idx].all() and np.isfinite(D.y[idx]).all()):
        raise TrainError(f"якорь {A}: в обучение вида {D.view} попала строка без опоры")
    if D.view != "N":
        rows = D.m.iloc[idx]
        rows = rows[rows["f"].notna()]
        if (pd.to_datetime(rows["t_max"]) >= pd.to_datetime(rows["date"])).any() or (pd.to_datetime(rows["tp_max"]) >= pd.to_datetime(rows["date"])).any():
            raise TrainError(f"якорь {A}: опора обучающей строки видела дату или цель строки (внутривыборочная)")


def fit_on(pr: pd.DataFrame, D: Design, fit: np.ndarray, A: int, sp: dict, seed: int):
    """(модель, число обучающих строк): строки `fit` якоря A (для вида O — только с опорой); параметры GF175 (`gbm.lgb_params`), 175 деревьев без остановки."""
    idx = train_rows(fit, D.ok, D.view)
    check_train(pr, idx, D, A)
    m = lgb.LGBMRegressor(**gbm.lgb_params(sp, seed, A, CFG.n, CFG)).fit(D.X[idx], D.y[idx])
    if m.booster_.num_trees() != CFG.n:
        raise TrainError("число деревьев не равно заданному")
    return m, len(idx)


def fit_model(pr: pd.DataFrame, D: Design, A: int, sp: dict, seed: int):
    """Обучение якоря A по `eng.make_split`; блок ES в обучение не входит."""
    fit, es, _, _ = eng.make_split(pr, A, sp)
    if np.intersect1d(fit, es).size:
        raise TrainError("блок ES входит в обучение")
    return fit_on(pr, D, fit, A, sp, seed)


def predict(m, D: Design, idx: np.ndarray) -> np.ndarray:
    """Сырой прогноз f = exp(деревья + смещение) с полом EPS (как `eng._pred`); у вида O на строке обязана быть опора."""
    if spec.uses_O(D.view) and not D.ok[idx].all():
        raise TrainError("прогноз вида O на строке без опоры")
    return np.clip(np.exp(m.predict(D.X[idx]) + D.off[idx]), eng.EPS, None)


def raw_series(pr: pd.DataFrame, D: Design, sp: dict, seed: int, years) -> tuple:
    """(таблица date, ticker, rv, f за `years`; мета обучений). Модель якоря обучается один раз на все свои годы."""
    parts, meta, cur = [], [], (None, None)
    for Y in years:
        A = f3.model_year(Y, spec.REFIT)
        if cur[0] != A:
            m, n = fit_model(pr, D, A, sp, seed)
            cur = (A, m)
            meta.append({"anchor": A, "seed": seed, "n_fit": n, "view": D.view})
        te = pr.index[pr["date"].dt.year == Y].to_numpy()
        parts.append(pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), f=predict(cur[1], D, te)))
    return pd.concat(parts, ignore_index=True), meta
