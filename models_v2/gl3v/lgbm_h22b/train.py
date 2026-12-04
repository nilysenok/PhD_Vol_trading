"""H22B: обучение шага (относительная цель, L2, параметры и зёрна как у F3 NOES). Закрытые `t3/eng`, `t3c3/fit` только импортируются.

Один шаг Y: пары t⁺ ≤ 31.12.(Y−2) (`eng.make_split`, деление P), блок Y−1 не используется, цель — `rel.train_target`, n_estimators = n_json без остановки.
Dev: Y ∈ 2017…2021; Y ≥ 2022 — отказ. `n_jobs` = 1 (core.make_params).
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22b import inputs, rel
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.t3c3 import fit as f3fit

H = 22
SEEDS = (42, 43, 44)
DEV_YEARS = (2017, 2018, 2019, 2020, 2021)


def build():
    """(panel, pr, X, ok): панель dev mix, медиана → относительные признаки → пары h = 22; X — RELCOLS (NaN остаются), ok — дата ≥ 12 бумаг."""
    inputs.use()
    panel = data.load("dev", "mix")
    cols = data.feature_names("diss")
    data._median_fill(panel, cols)
    core.assert_no_harj(cols)
    r, ok, lm = rel.rel_features(panel)
    panel[rel.RELCOLS], panel["ok_d"], panel["lm252"] = r, ok, lm
    pr = data.pairs(panel, H, "O").reset_index(drop=True)
    assert max(pr["tp"].max(), pr["date"].max()) <= inputs.CUT
    return panel, pr, pr[rel.RELCOLS].to_numpy(float), pr["ok_d"].to_numpy(bool)


def spec() -> dict:
    return f3fit.noes_spec()


def split_fit(pr: pd.DataFrame, Y: int, sp: dict | None = None) -> np.ndarray:
    return eng.make_split(pr, Y, sp or spec())[0]


def fit_step(pr, X, ok, Y: int, seed: int, perm_seed: int | None = None, sp: dict | None = None, params=None) -> dict:
    """Одно обучение шага Y; perm_seed ≠ None — контроль: цель обучения переставлена внутри даты цели (блоками), тест не трогается."""
    if Y not in DEV_YEARS and sp is None:
        raise SystemExit(f"отказ: шаг {Y} вне dev (2017–2021)")
    sp = sp or spec()
    fit, _es, test, _ = eng.make_split(pr, Y, sp)
    edge = pd.Timestamp(Y - 2, 12, 31)
    zf = rel.train_target(pr, edge).reindex(fit).to_numpy()
    keep = np.isfinite(zf) & ok[fit]
    fit, y = fit[keep], zf[keep]
    assert pr.loc[fit, "tp"].max() <= edge, "в обучении пара с t⁺ после границы"
    if perm_seed is not None:
        y = rel.perm_in_blocks(y, pr.loc[fit, "tp"].to_numpy(), np.random.default_rng([perm_seed, Y]))
    (n,) = sp["ntrees"]
    t0, c0 = time.time(), time.process_time()
    p = params or eng._params(sp, H, seed, Y, n)
    m = lgb.LGBMRegressor(**p).fit(X[fit], y)
    trees = int(m.booster_.num_trees())
    assert 1 <= trees <= n, "число деревьев вне [1, n_json]"
    zh = np.full(len(test), np.nan)
    okt = ok[test]
    zh[okt] = m.predict(X[test][okt])
    te = pr.loc[test, ["date", "ticker", "tp"]].assign(rv=pr.loc[test, "y"].to_numpy(), zhat=zh, year=Y)
    meta = {"year": Y, "seed": seed, "perm": perm_seed is not None, "n_fit": int(len(fit)), "n_test": int(len(test)), "n_trees": trees,
            "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "cpu_s": time.process_time() - c0, "wall_s": time.time() - t0}
    return {"test": te.reset_index(drop=True), "meta": meta}
