"""Шаги обучения по тикерам на опоре: 17 моделей (по бумаге), каждая учит остаток к `ln f` своей бумаги через init_score (вид `O`).

Остаток — вычитанием (цель y − ln f), прогноз = ln f + выход деревьев; не `init_score` (при нём LightGBM отключает начальное среднее — известный ответ: нулевое начальное приближение = без опоры).
Общая часть `ticker_run`: модель бумаги видит только строки своей бумаги из обучающего набора шага; при опоре строки без опоры отбрасываются (из обучения и блока остановки), строка оценки без опоры — отказ.
Без опоры (H = None) и с маской IRAO функция воспроизводит прежние ряды по тикерам (h22: `lgbm_h22t.shagi_t` H40, h5: `lgbm_h5c.fit` H5-22) — известный ответ. Окна и правила малой выборки — импорт, не копия.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22t import reglam as rg
from models_v2.gl3v.lgbm_h5b import train as T5
from models_v2.gl3v.lgbm_h5c import fit as h5fit
from models_v2.gl3v.lgbm_nhtik import opora
from models_v2.gl3v.t3 import core
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3s3 import fit as t3s3
from models_v2.gl3v.t3s4 import fit as lf

ParamsOf = Callable[[int, int], dict]


def _fit_one(p: dict, X, y, f_t, e_t, H, patience: int | None) -> lgb.LGBMRegressor:
    """Остаток вычитанием: цель y − H (LightGBM при init_score отключает начальное среднее boost_from_average, а у остатка среднее не нулевое); H = None — прежний путь."""
    h = (lambda i: 0.0) if H is None else (lambda i: H[i])  # noqa: E731
    kw: dict = {}
    if patience is not None:
        kw = {"eval_set": [(X[e_t], y[e_t] - h(e_t))], "callbacks": [lgb.early_stopping(patience, verbose=False)]}
    return lgb.LGBMRegressor(**p).fit(X[f_t], y[f_t] - h(f_t), **kw)


def ticker_run(pr: pd.DataFrame, X, y, H, fit, es, test, params_of: ParamsOf, patience: int | None) -> tuple:
    """(кадр date, ticker, rv, f; мета по бумагам). H — ln f на строках pr или None; es — блок остановки (пустой при patience None)."""
    if H is not None:
        fit, es = opora.has(H, fit), opora.has(H, es)
        if not np.isfinite(H[np.asarray(test)]).all():
            raise SystemExit("отказ: у строки оценки нет опоры")
    tk, parts, es_parts, metas, t0 = pr["ticker"].to_numpy(), [], [], [], time.time()
    for t in sorted(set(tk)):
        f_t, e_t, t_t = (a[tk[a] == t] for a in (np.asarray(fit), np.asarray(es), np.asarray(test)))
        p = params_of(len(f_t), len(fit))
        if H is not None and (len(f_t) < 2 * p["min_child_samples"] or (patience is not None and len(e_t) == 0)):
            raw, bi, ntr, raw_e = H[t_t], 0, 0, H[e_t]  # мало строк с опорой для разбиения (шаг 2017 h22: пары с опорой — с 10.2015): деревьев нет, прогноз = опора
        else:
            m = _fit_one(p, X, y, f_t, e_t, H, patience)
            bi = int(m.best_iteration_ or m.booster_.current_iteration()) if patience is not None else None
            add_t, add_e = (0.0, 0.0) if H is None else (H[t_t], H[e_t])
            raw, ntr = m.predict(X[t_t], num_iteration=bi) + add_t, int(m.booster_.num_trees())
            raw_e = m.predict(X[e_t], num_iteration=bi) + add_e if len(e_t) else np.zeros(0)
        with np.errstate(over="ignore"):
            f = np.clip(np.exp(raw), core.EPS, None)
            f_es = np.clip(np.exp(raw_e), core.EPS, None)
        parts.append(pd.DataFrame({"date": pr["date"].to_numpy()[t_t], "ticker": t, "rv": pr["y"].to_numpy()[t_t], "f": f}))
        es_parts.append(pd.DataFrame({"date": pr["date"].to_numpy()[e_t], "ticker": t, "rv": pr["y"].to_numpy()[e_t], "f_es": f_es}))
        metas.append({"ticker": t, "n_fit": len(f_t), "n_es": len(e_t), "n_test": len(t_t), "n_trees": ntr, "best_iteration": bi,
                      "max_tp_fit": str(pr.loc[f_t, "tp"].max().date()), "min_child": p["min_child_samples"]})
    te = pd.concat(parts, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
    if len(te) != len(test) or not np.isfinite(te["f"]).all():
        raise SystemExit("отказ: ряд шага не покрыл строки теста или не конечен")
    return te, {"models": metas, "n_models": len(metas), "wall_s": round(time.time() - t0, 3), "lightgbm": lgb.__version__, "n_nonfinite": int((~np.isfinite(te["f"])).sum()),
                "_es": pd.concat(es_parts, ignore_index=True)}


def step22(pr, X, y, H, Y: int, seed: int, excl: np.ndarray | None = None) -> dict:
    """h22: окно шага Y — `lgbm_h22t.reglam.split` (fit t⁺ ≤ 31.12.(Y−2), блок остановки — год Y−1, тест — год Y); правило малой выборки — `reglam.small_params`, потолок 1471.
    excl — маска IRAO (только для известного ответа H40); у вида `O` не применяется."""
    spec = f3.noes_spec()
    fit, es, test = rg.split(pr, Y, spec)
    if excl is not None:
        fit = rg.drop_defect(fit, excl)
    mk = lambda n, N: rg.small_params(rg.base_params(spec, seed, Y, 1), n, rg.CAP["H40"])  # noqa: E731
    te, meta = ticker_run(pr, X, y, H, fit, es, test, mk, core.PATIENCE)
    meta.pop("_es")
    return {"test": te, "meta": {**meta, "h": 22, "year": Y, "seed": seed}}


def step5(w, X15, H, A: int, seed: int, excl: np.ndarray | None = None) -> dict:
    """h5: якорь A (раз в 2 года), обучение t⁺ ≤ 31.12.(A−1) (`lgbm_h5c.fit.fit_rows`), правило H5-22 (листьев 4, min_child = max(5, round(m0·n/N))), 175 деревьев без остановки;
    тест — годы, которые прогнозирует модель якоря A (`t3s3.model_year`). excl — маска IRAO (только известный ответ H5-22)."""
    pr, sp = w.pr, T5.gf_spec()
    fit, _ = h5fit.fit_rows(pr, A, sp, excl if excl is not None else np.zeros(len(pr), bool))
    p = h5fit.params(sp, seed, A)
    mk = lambda n, N: {**p, "num_leaves": 4, "min_child_samples": max(5, round(p["min_child_samples"] * n / N))}  # noqa: E731
    years = [Y for Y in range(2017, 2022) if t3s3.model_year(Y, T5.spec.REFIT) == A]
    test = pr.index[pr["date"].dt.year.isin(years)].to_numpy()
    te, meta = ticker_run(pr, X15, w.y, H, fit, np.array([], int), test, mk, None)
    meta.pop("_es")
    return {"test": te, "meta": {**meta, "h": 5, "year": A, "seed": seed, "njobs": lf.NJOBS}}
