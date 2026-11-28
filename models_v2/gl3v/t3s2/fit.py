"""Р5-SIMPLGB: расчёт рядов кандидатов LightGBM h5. Копия не-refit пути `t3.eng.fit_one` (P-деление, ES блок Y−2…Y−1, очистка по t⁺) с
выбором подмножества признаков и расписанием переобучения: модель шага Ym прогнозирует годы Ym … Ym+R−1. При R = 1 и 23 признаках
результат побитно равен `US.L4` (тест вложения). Блок ранней остановки в обучение не входит (`eng.make_split`)."""
from __future__ import annotations

import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.t3 import eng, keys
from models_v2.gl3v.t3c6 import fit as f6
from models_v2.gl3v.t3s2 import spec as S

FIRST = 2017


def model_year(Y: int, R: int) -> int:
    """Год шага, чья модель прогнозирует год Y: расписание от 2017 с периодом R (абсолютное, не зависит от окна счёта)."""
    return FIRST + R * ((Y - FIRST) // R)


def columns(cols: list, names) -> list:
    """Индексы признаков в порядке столбцов панели: 23 собственных (как у L4) или именованное подмножество."""
    if names is None:
        return f6.own_idx(cols)
    missing = [n for n in names if n not in cols]
    if missing:
        raise ValueError(f"признаков нет в панели: {missing}")
    return [i for i, c in enumerate(cols) if c in set(names)]


def fit_model(pr, X, y, Y, spec, seed):
    """Модель шага Y: fit по P-делению с очисткой по t⁺, ES — блок Y−2…Y−1 (patience 50)."""
    fit, es, _, _ = eng.make_split(pr, Y, spec)
    m = lgb.LGBMRegressor(**eng._params(spec, S.H, seed, Y))
    return m.fit(X[fit], y[fit], eval_set=[(X[es], y[es])], callbacks=[lgb.early_stopping(eng.PATIENCE, verbose=False)]), len(fit)


def forecast(state: dict, seed: int, years) -> tuple:
    """(прогноз по годам `years`, мета шагов, имена признаков). Модель шага Ym обучается один раз и прогнозирует все свои годы из `years`."""
    spec, names, R = S.spec_of(state)
    pr, X, y, cols = eng.matrix(S.H, spec["feat"], "full")
    idx = columns(cols, names)
    Xs, parts, meta, cur = X[:, idx], [], [], (None, None, None)
    for Y in years:
        Ym = model_year(Y, R)
        if cur[0] != Ym:
            t0 = time.time()
            m, n_fit = fit_model(pr, Xs, y, Ym, spec, seed)
            cur = (Ym, m, {"model_year": Ym, "n_fit": n_fit, "n_trees": int(m.booster_.num_trees()), "wall_s": round(time.time() - t0, 3)})
        test = pr.index[pr["date"].dt.year == Y].to_numpy()
        f = eng._pred(cur[1], Xs, test)
        parts.append(pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=f))
        meta.append({"year": Y, **cur[2], "n_test": len(test)})
    return pd.concat(parts, ignore_index=True), meta, [cols[i] for i in idx]


def compute(k: str, state: dict, stage: str) -> None:
    """Ряд кандидата k (dev: шаги 2017–2021; full: 2022–2025) по зарегистрированной паре; готовый ряд не перезаписывается."""
    S.registered(k, state, stage)
    ps = S.paths(k, stage)
    keys.refuse_overwrite(*ps, *[p.with_suffix(".json") for p in ps])
    years = S.DEV_YEARS if stage == "dev" else S.FULL_ADD_YEARS
    for seed, p in zip(S.SEEDS, ps):
        fc, meta, cols = forecast(state, seed, years)
        assert np.isfinite(fc["f"]).all() and (fc["f"] > 0).all()
        info = {"id": S.series_id(k, stage), "h": S.H, "seed": seed, "state": state, "stage": stage, "features": cols, "lightgbm": lgb.__version__,
                "code_sha": S.code_sha(), "params_sha": S.params_sha(k, state, stage), "data_sha": keys.data_sha(), "years": list(years), "steps": meta}
        fc.to_parquet(p.with_suffix(".tmp"))
        os.replace(p.with_suffix(".tmp"), p)
        p.with_suffix(".json").write_text(json.dumps(info, indent=1, sort_keys=True, default=float))
