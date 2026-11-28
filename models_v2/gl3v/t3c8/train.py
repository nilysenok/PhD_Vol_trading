"""T3, цикл 8: обучение ступеней LM, QO (h = 22, основа NOES цикла 3) и сырого ряда P1raw, W1 (h = 1, основа RG4 + K1p цикла 2).

Закрытые `t3/*`, `t3c3/*`, `t3c5/*` только импортируются. После регистрации этот файл не правится.
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import wf
from models_v2.gl3v.t3 import c2core, core, eng, post
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c5 import fit as f5
from models_v2.gl3v.t3c8 import layers as lay

EPS = core.EPS
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def spec22() -> dict:
    return f3.noes_spec()


def spec1(scope: str) -> dict:
    return f5.spec_of("RG4f", scope)  # RG4 + HP шагов ≥ 2022 — покомпонентная медиана 2018–2021 (как у F2f)


def fit_qo(pr, X, y, Y, spec, seed) -> dict:
    """NOES с целью QLIKE по ln F: стартовая оценка — среднее ln RV fit-части (запоминается и прибавляется к выходу), `max_delta_step`."""
    fit, es, test, _ = eng.make_split(pr, Y, spec)
    (n,) = spec["ntrees"]
    p = eng._params(spec, 22, seed, Y, n)
    p.update(objective=lay.qlike_objective(), max_delta_step=lay.MAX_STEP)
    b = float(y[fit].mean())
    m = lgb.LGBMRegressor(**p).fit(X[fit], y[fit], init_score=np.full(len(fit), b))
    assert 1 <= m.booster_.num_trees() <= n
    f = np.clip(np.exp(m.predict(X[test]) + b), EPS, None)
    te = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=f)
    return {"test": te, "meta": {"year": Y, "n_fit": len(fit), "n_test": len(test), "n_trees": int(m.booster_.num_trees()), "init": b,
                                 "max_tp_fit": str(pr.loc[fit, "tp"].max().date())}}


def forecast22(step: str, seed: int, scope: str, years=None):
    """(прогноз, метаданные шагов, число признаков) для LM или QO на h = 22."""
    spec = spec22()
    pr, X, y, _, _, cols = c2core.matrix2(22, spec["feat"], "ln", scope)
    years = years or list(wf.STEPS[scope])
    if step == "LM":
        X = np.hstack([X, np.nan_to_num(lay.memory_features(pr), nan=0.0, posinf=0.0, neginf=0.0)])
        parts = [f3.fit_noes(pr, X, y, Y, spec, seed) for Y in years]
    else:
        parts = [fit_qo(pr, X, y, Y, spec, seed) for Y in years]
    return pd.concat([q["test"] for q in parts], ignore_index=True), [q["meta"] for q in parts], X.shape[1]


def fit_one_w(pr, X, y, off, valid, Y, spec, h, seed, half: float) -> dict:
    """Шаг Y ветки gbdt + ES (как `c2core.fit_one`), но fit-часть с весами по возрасту; ES-блок без весов."""
    fit, es, test, _ = eng.make_split(pr, Y, spec)
    fit = fit[valid[fit]]
    w = lay.age_weights(pr.loc[fit, "date"], half)
    m = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y)).fit(
        X[fit], y[fit], sample_weight=w, eval_set=[(X[es], y[es])], callbacks=[lgb.early_stopping(core.PATIENCE, verbose=False)])
    k2 = ["date", "ticker"]
    te = pr.loc[test, k2].assign(rv=pr.loc[test, "y"].to_numpy(), f=c2core.pred(m, X, off, test))
    ed = pr.loc[es, k2].assign(rv=pr.loc[es, "y"].to_numpy(), f_es=c2core.pred(m, X, off, es), step=Y)
    return {"test": te, "es": ed, "meta": {"year": Y, "n_fit": len(fit), "n_trees": int(m.booster_.num_trees()), "max_tp_fit": str(pr.loc[fit, "tp"].max().date())}}


def forecast1(step: str, seed: int, scope: str, years=None):
    """h = 1: (прогноз теста, прогноз ES-блоков, метаданные). P1raw — без поправки (K1p/KL1 — вне), W1 — с весами, K1p — на выходе."""
    spec = spec1(scope)
    pr, X, y, off, valid, cols = c2core.matrix2(1, spec["feat"], "ln", scope)
    years = years or list(wf.STEPS[scope])
    if step == "P1":
        parts = [c2core.fit_one(pr, X, y, off, valid, Y, spec, 1, seed) for Y in years]
    else:
        parts = [fit_one_w(pr, X, y, off, valid, Y, spec, 1, seed, lay.AGE_HALF_H1) for Y in years]
    fc, es = pd.concat([q["test"] for q in parts], ignore_index=True), pd.concat([q["es"] for q in parts], ignore_index=True)
    return (fc if step == "P1" else post.apply_k("K1p", fc, es)), es, [q["meta"] for q in parts]


def spec_json(step: str, scope: str) -> str:
    return json.dumps(spec1(scope) if step in ("P1", "W1") else spec22(), sort_keys=True, default=str)
