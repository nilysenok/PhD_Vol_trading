"""Проб-обучения шага F3 / MON с вариациями исключения (для проверки гипотез Г1′–Г12). Схема шага — точно `lgbm_h22t.shagi_t.global_step` (P-деление, n = n_json, gbdt, без остановки,
`n_jobs` = 1); меняется только то, что названо параметром: набор исключаемых строк, нулевые веса, число деревьев при прогнозе, карта бинов.
Только dev: панель `lgbm_h22n.panel` (отсечка при чтении ≤ 2021-12-31). Файлов не пишет: кэш и таблицы — в `runs.py`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22t import reglam as rg
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c7 import fit as f7

warnings.filterwarnings("ignore", message="X does not have valid feature names")
EPS = rg.EPS


def split(pr, Y: int) -> tuple:
    """(fit, es, test) закрытого P-деления F3 (es у F3 / MON не используется — остановки нет)."""
    return rg.split(pr, Y, f3.noes_spec())


def params(cols, seed: int, Y: int, mono: bool = False, n: int | None = None, **over) -> dict:
    spec = f3.noes_spec()
    p = rg.base_params(spec, seed, Y, spec["ntrees"][0] if n is None else n)
    if mono:
        p["monotone_constraints"] = f7.mono_vector(cols)
    p.update(over)
    return p


def fit_model(pr, X, y, cols, Y: int, seed: int, drop=None, w0=None, mono: bool = False, feat=None, **over) -> dict:
    """Шаг (Y, seed). drop — индексы строк панели, выкинутые из обучения; w0 — индексы с нулевым весом (строка остаётся, градиент 0); feat — индексы столбцов признаков (None — все 234).
    Возвращает модель, fit-индексы, прогноз ln на тесте (`raw`), число деревьев."""
    fit, _, test = split(pr, Y)
    use = fit if drop is None else fit[~np.isin(fit, np.asarray(list(drop), int))]
    w = None
    if w0 is not None:
        w = np.where(np.isin(use, np.asarray(list(w0), int)), 0.0, 1.0)
    Xs = X if feat is None else X[:, feat]
    t0 = time.time()
    m = lgb.LGBMRegressor(**params(cols, seed, Y, mono, **over)).fit(Xs[use], y[use], sample_weight=w)
    return {"m": m, "use": use, "test": test, "raw": m.predict(Xs[test]), "n_trees": int(m.booster_.num_trees()), "wall_s": round(time.time() - t0, 1)}


def f_of(raw: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return np.clip(np.exp(raw), EPS, None)


def ql(rv, f) -> np.ndarray:
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def m17(pr, test, raw, mask=None) -> float:
    """М17 ряда (среднее по бумагам от среднего QLIKE бумаги) на строках test (mask — булева маска по test)."""
    d = pr.loc[test, ["ticker", "y", "tp"]].reset_index(drop=True)
    q = ql(d["y"].to_numpy(), f_of(raw))
    if mask is not None:
        d, q = d[mask], q[mask]
    return float(pd.Series(q, index=d.index).groupby(d["ticker"]).mean().mean())


def mask_0204(pr, test) -> np.ndarray:
    tp = pr.loc[test, "tp"].reset_index(drop=True)
    return ((tp >= "2020-02-01") & (tp <= "2020-04-30")).to_numpy()
