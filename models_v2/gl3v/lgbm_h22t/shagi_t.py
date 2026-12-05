"""Шаги обучения листа: общие модели F3 / MON (с исключением IRAO или без — известный ответ) и модели по тикерам H40, H41, H42.

Общая модель = `t3c3.fit.fit_noes` / `t3c7.fit.fit_noes` (gbdt, n = n_json, без остановки), отличие — только fit без задетых пар. Модель бумаги: только строки своей бумаги,
настройки малой выборки (`reglam.small_params`), остановка по L2 на блоке Y−1 той же бумаги; H41 — init_score = сырой ln-прогноз общей F3x того же шага и зерна, потолок 50 деревьев.
Контроль «чужой бумаги»: ряд бумаги i строится моделью соседа по алфавиту next(i) = j, применённой к строкам бумаги i.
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
from models_v2.gl3v.t3 import core
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c7 import fit as f7

warnings.filterwarnings("ignore", message="X does not have valid feature names")


def _f(raw: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return np.clip(np.exp(raw), rg.EPS, None)


def global_step(kind: str, pr, X, y, cols, Y: int, seed: int, excl: np.ndarray) -> dict:
    """kind: F3 | MON (без исключения, известный ответ) или F3x | MONx (23 пары IRAO вне fit). Прогноз теста и сырой ln-прогноз на всех строках панели (для init_score H41)."""
    spec = f3.noes_spec()
    fit, es, test = rg.split(pr, Y, spec)
    n_def = int(excl[fit].sum())
    if kind.endswith("x"):
        fit = rg.drop_defect(fit, excl)
    p = rg.base_params(spec, seed, Y, spec["ntrees"][0])
    if kind.startswith("MON"):
        p["monotone_constraints"] = f7.mono_vector(cols)
    t0 = time.time()
    m = lgb.LGBMRegressor(**p).fit(X[fit], y[fit])
    raw = m.predict(X)
    te = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=_f(raw[test]))
    meta = {"kind": kind, "seed": seed, "year": Y, "n_fit": len(fit), "n_test": len(test), "n_defect_in_fit_split": n_def, "n_trees": int(m.booster_.num_trees()),
            "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "wall_s": round(time.time() - t0, 3), "lightgbm": lgb.__version__}
    return {"test": te, "raw": raw, "meta": meta}


def _fit_one(p: dict, X, y, f_t, e_t, init) -> lgb.LGBMRegressor:
    """Модель бумаги: остановка по L2 на блоке e_t; H41 — init_score на fit и eval_init_score на блоке (метрика остановки считается от init)."""
    kw = {"eval_set": [(X[e_t], y[e_t])], "callbacks": [lgb.early_stopping(core.PATIENCE, verbose=False)]}
    if init is not None:
        kw |= {"init_score": init[f_t], "eval_init_score": [init[e_t]]}
    return lgb.LGBMRegressor(**p).fit(X[f_t], y[f_t], **kw)


def _best(m) -> int:
    return int(m.best_iteration_ or m.booster_.current_iteration())


def ticker_step(kind: str, pr, X, y, cols, Y: int, seed: int, excl: np.ndarray, init: np.ndarray | None = None) -> dict:
    """kind: H40 | H41 | H42. init (H41) — сырой ln-прогноз F3x шага на всех строках панели; для H40 и H42 обязан быть None.
    Возвращает ряд теста с прогнозом модели своей бумаги `f` и модели соседа `f_alien` (контроль), метаданные по бумагам."""
    if (init is None) != (kind != "H41"):
        raise ValueError("init_score нужен ровно у H41")
    spec = f3.noes_spec()
    fit, es, test = rg.split(pr, Y, spec)
    fit = rg.drop_defect(fit, excl)
    tk = pr["ticker"].to_numpy()
    nb = rg.neighbor(set(tk))
    prev = {v: k for k, v in nb.items()}
    own, alien, metas, t0 = [], [], [], time.time()
    for t in sorted(nb):
        f_t, e_t, t_t, a_t = (a[tk[a] == b] for a, b in ((fit, t), (es, t), (test, t), (test, prev[t])))
        p = rg.small_params(rg.base_params(spec, seed, Y, 1), len(f_t), rg.CAP[kind])
        if kind == "H42":
            p["monotone_constraints"] = f7.mono_vector(cols)
        m = _fit_one(p, X, y, f_t, e_t, init)
        bi = _best(m)
        for rows, out in ((t_t, own), (a_t, alien)):
            raw = m.predict(X[rows], num_iteration=bi) + (0.0 if init is None else init[rows])
            out.append(pd.DataFrame({"date": pr["date"].to_numpy()[rows], "ticker": tk[rows], "rv": pr["y"].to_numpy()[rows], "f": _f(raw)}))
        metas.append({"ticker": t, "n_fit": len(f_t), "n_es": len(e_t), "n_test": len(t_t), "min_child": p["min_child_samples"], "best_iteration": bi, "n_trees": int(m.booster_.num_trees()),
                      "max_tp_fit": str(pr.loc[f_t, "tp"].max().date()), "max_tp_es": str(pr.loc[e_t, "tp"].max().date()), "es_l2": float(m.best_score_["valid_0"]["l2"]), "neighbor": nb[t]})
    te = pd.concat(own, ignore_index=True)
    al = pd.concat(alien, ignore_index=True).rename(columns={"f": "f_alien"})[["date", "ticker", "f_alien"]]
    te = te.merge(al, on=["date", "ticker"], how="left", validate="one_to_one")
    if len(te) != len(test) or te["f_alien"].isna().any():
        raise ValueError("ряд теста не покрыл строки года Y или нет прогноза соседа")
    meta = {"kind": kind, "seed": seed, "year": Y, "n_models": len(metas), "n_fit_total": int(sum(m["n_fit"] for m in metas)), "n_test": len(te), "tickers": metas, "wall_s": round(time.time() - t0, 3),
            "lightgbm": lgb.__version__, "n_nonfinite": int((~np.isfinite(te[["f", "f_alien"]].to_numpy())).sum())}
    return {"test": te.sort_values(["date", "ticker"]).reset_index(drop=True), "meta": meta}
