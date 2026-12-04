"""Члены ансамбля h22 круга 2 (карточки H22-29, H22-30, H22-31) и проход схемы F3 для известного ответа (`F3k`).

Схема F3 (`t3c3.fit.fit_noes`): модель года Y — пары с t⁺ ≤ 31.12.(Y−2) (`eng.make_split`, P-деление, esy 1), цель ln RV t+22, L2, n = n_json, без остановки.
Отличия членов от F3 — только перечисленные в карточках (`EXTRA`); все прочие гиперпараметры берутся из `eng._params` (json диссертации). Закрытые модули только импортируются.
После регистрации карточек файл не правится (ключ рядов включает его sha).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.t3c3 import fit as f3

warnings.filterwarnings("ignore", message="X does not have valid feature names")
H, SEEDS, YEARS = 22, (42, 43, 44), (2017, 2018, 2019, 2020, 2021)
MEMBERS = ("F3k", "H29", "H30", "H31")
THIN = 5  # H22-31: шаг прореживания по датам и число подмоделей
BAG_FRAC = 0.6022489208534375  # H22-30: доля дат на дерево = subsample F3 (json), не подбирается
EXTRA = {"F3k": {}, "H29": {"linear_tree": True, "linear_lambda": 0.0}, "H30": {"extra_trees": True, "colsample_bytree": 0.3}, "H31": {}}  # n_jobs = 1 у всех (H22-29_ADD1)


def params(member: str, seed: int, Y: int) -> dict:
    """Параметры LightGBM шага: F3 (json, n_json деревьев, n_jobs 1) плюс отличия члена из карточки."""
    spec = f3.noes_spec()
    return {**eng._params(spec, H, seed, Y, int(spec["ntrees"][0])), **EXTRA[member]}


def check_window(pr: pd.DataFrame, fit: np.ndarray, test: np.ndarray, Y: int) -> None:
    """PIT-границы шага: обучение — пары с t⁺ ≤ 31.12.(Y−2) (год Y−1 не входит), тест — год Y, пересечения нет."""
    if pr.loc[fit, "tp"].max() > pd.Timestamp(Y - 2, 12, 31):
        raise ValueError(f"шаг {Y}: в обучении пара с t⁺ после 31.12.{Y - 2}")
    if not (pr.loc[test, "date"].dt.year == Y).all() or np.intersect1d(fit, test).size:
        raise ValueError(f"шаг {Y}: тест не год Y или пересекается с обучением")


def date_codes(pr: pd.DataFrame) -> np.ndarray:
    """Номер даты каждой строки среди различных дат пар (по возрастанию, с 0); номер даты d зависит только от дат ≤ d."""
    return np.unique(pr["date"].to_numpy("datetime64[ns]"), return_inverse=True)[1]


def thin_classes(pr: pd.DataFrame, fit: np.ndarray, step: int = THIN) -> list:
    """H22-31: классы вычетов номера даты по модулю step внутри обучающего набора; не пересекаются, в сумме дают `fit`."""
    rank = date_codes(pr)[fit]
    return [fit[rank % step == j] for j in range(step)]


def date_mask(n_dates: int, frac: float, seed: int, k: int) -> np.ndarray:
    """H22-30: маска дат дерева k — каждая дата входит независимо с вероятностью frac; генератор от (зерно, k)."""
    return np.random.default_rng([seed, k]).random(n_dates) < frac


def date_bag_objective(inv: np.ndarray, frac: float, seed: int):
    """Цель L2 с bagging по датам: строки не вошедших дат (inv — код даты строки) получают g = h = 0; вошедшие — g = f − y, h = 1. Вызывается по разу на дерево."""
    n_dates, state = int(inv.max()) + 1, {"k": 0}

    def obj(y_true, y_pred):
        m = date_mask(n_dates, frac, seed, state["k"])[inv].astype(float)
        state["k"] += 1
        return (np.asarray(y_pred) - np.asarray(y_true)) * m, m
    obj.state = state
    return obj


def predict_raw(models: list, Xt: np.ndarray, init: float = 0.0) -> np.ndarray:
    """ln-прогноз: среднее ln-прогнозов моделей (геометрическое среднее F) плюс init (H22-30)."""
    return np.mean([m.predict(Xt) for m in models], axis=0) + init


def fit_step(member: str, pr, X, y, Y: int, seed: int) -> dict:
    """Один шаг (зерно, год): прогноз теста и метаданные. F3k, H29 — одна модель; H30 — цель с bagging по датам; H31 — пять подмоделей на классах вычетов."""
    spec = f3.noes_spec()
    fit, _, test, _ = eng.make_split(pr, Y, spec)
    check_window(pr, fit, test, Y)
    p, t0, init, models = params(member, seed, Y), time.time(), 0.0, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if member == "H30":
            inv = np.unique(date_codes(pr)[fit], return_inverse=True)[1]
            init = float(y[fit].mean())
            obj = date_bag_objective(inv, BAG_FRAC, seed)
            models = [lgb.LGBMRegressor(**{**p, "objective": obj}).fit(X[fit], y[fit], init_score=np.full(len(fit), init))]
        else:
            for idx in (thin_classes(pr, fit) if member == "H31" else [fit]):
                models.append(lgb.LGBMRegressor(**p).fit(X[idx], y[idx]))
    raw = predict_raw(models, X[test], init)
    with np.errstate(over="ignore"):
        f = np.clip(np.exp(raw), core.EPS, None)
    te = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=f)
    meta = {"member": member, "seed": seed, "year": Y, "n_fit": len(fit), "n_test": len(test), "n_models": len(models), "n_trees": [int(m.booster_.num_trees()) for m in models],
            "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "n_nonfinite": int((~np.isfinite(f)).sum()), "wall_s": round(time.time() - t0, 3), "lightgbm": lgb.__version__,
            "n_jobs": int(p["n_jobs"])}
    return {"test": te, "meta": meta}
