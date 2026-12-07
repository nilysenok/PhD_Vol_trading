"""Обучение GF175 точки сетки: пары с t⁺ ≤ spec.TRAIN_END (по умолчанию 31.12.2017), 15 признаков F15, зерно; прогноз только запрошенных строк."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nht import guard, spec
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s4 import fit as lf


def train_idx(pr: pd.DataFrame, end: pd.Timestamp) -> np.ndarray:
    return pr.index[pd.to_datetime(pr["tp"]) <= end].to_numpy()


def params(sp: dict, p: spec.Point, seed: int) -> dict:
    """Действующие параметры GF175 (`t3s4.fit.params`, шаг 2019) + листья, шаг и число деревьев точки."""
    q = lf.params(sp, seed, 2019, p.trees)
    q.update(num_leaves=int(p.leaves), learning_rate=spec.lr_of(p))
    return q


def fit_point(pr, Xs, y, sp: dict, p: spec.Point, seed: int, end: pd.Timestamp | None = None):
    """Модель точки p: обучение t⁺ ≤ end (по умолчанию spec.TRAIN_END); граница guard.TRAIN_MAX проверяется независимо."""
    idx = train_idx(pr, spec.TRAIN_END if end is None else end)
    guard.check_train(pr, idx)
    m = lgb.LGBMRegressor(**params(sp, p, seed)).fit(Xs[idx], y[idx])
    if m.booster_.num_trees() != p.trees:
        raise RuntimeError("число деревьев не равно заданному")
    return m


def predict(m, Xs, pr: pd.DataFrame, mask) -> pd.DataFrame:
    """(date, ticker, tp, rv, f) строк маски: f = exp(прогноз ln RV), как `eng._pred`."""
    te = pr.index[np.asarray(mask)].to_numpy()
    return pr.loc[te, ["date", "ticker", "tp"]].assign(rv=pr.loc[te, "y"].to_numpy(), f=eng._pred(m, Xs, te)).reset_index(drop=True)
