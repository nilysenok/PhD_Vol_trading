"""T3, цикл 2: движок ступеней M1 (признаки mix), Y1 (цель ln(RV/rv_m)), RG (регуляризация) — ветка gbdt + ES.

Новые поля спецификации (только у конфигураций цикла 2, BASE цикла 1 не расширяется): tgt 'ln' | 'rel'; dart_past (c2dart).
Цель rel: ŷ = ln(RV_{t+h}+eps) − ln(rv_m+eps); прогноз f = exp(ŷ + ln(rv_m+eps)); rv_m — лаг-признак (окно до t−1), не HAR-J.
Строки с нефинитным rv_m (17 строк 2014) исключаются из fit; в ES и тесте их быть не должно (assert).
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t3 import core, eng, keys, post

EPS, PATIENCE, OUT = core.EPS, core.PATIENCE, core.OUT
_C: dict = {}


def matrix2(h: int, feat: str, tgt: str = "ln", scope: str = "dev"):
    """(pr, X, y, off, valid, cols): y — цель обучения (ln или ln-отношение), off — ln(rv_m + eps) (0 при tgt='ln'), valid — маска fit."""
    key = (h, feat, tgt, scope)
    if key in _C:
        return _C[key]
    if feat.startswith("mix"):
        panel = data.load(scope, "mix")
        cols = data.feature_names("diss")
        panel["rvm_raw"] = panel["rv_m"]
        if feat.endswith("_med"):
            data._median_fill(panel, cols)
        pr = data.pairs(panel, h, "O").reset_index(drop=True)
        core.assert_no_harj(cols)
        X = pr[cols].to_numpy(float)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0) if feat.endswith("_med") else np.where(np.isfinite(X), X, np.nan)
        assert max(pr["tp"].max(), pr["date"].max()) <= data.CUT[scope]
        rvm = pr["rvm_raw"].to_numpy(float)
    else:
        assert tgt == "ln", "цель rel — только на mix"
        pr, X, _, cols = eng.matrix(h, feat, scope)
        rvm = np.ones(len(pr))
    ylog = np.log(pr["y"].to_numpy(float) + EPS)
    ok = np.isfinite(rvm) & (rvm > 0)
    off = np.where(ok, np.log(np.where(ok, rvm, 1.0) + EPS), 0.0) if tgt == "rel" else np.zeros(len(pr))
    valid = ok if tgt == "rel" else np.ones(len(pr), bool)
    _C.clear()
    _C[key] = (pr, X, ylog - off, off, valid, cols)
    return _C[key]


def pred(m, X, off, idx, n=None):
    kw = {} if n is None else {"num_iteration": int(n)}
    return np.clip(np.exp(m.predict(X[idx], **kw) + off[idx]), EPS, None)


def fit_one(pr, X, y, off, valid, Y, spec, h, seed) -> dict:
    """Шаг Y, ветка gbdt + ES (как eng.fit_one без refit/S1e): прогноз теста, ES-блока, метаданные."""
    fit, es, test, _ = eng.make_split(pr, Y, spec)
    fit = fit[valid[fit]]
    assert valid[es].all() and valid[test].all(), "нефинитный rv_m в ES/тесте"
    t0, c0 = time.time(), time.process_time()
    kw = {"eval_metric": eng.qlike_eval} if spec["metric"] == "qlike" else {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y)).fit(
            X[fit], y[fit], eval_set=[(X[es], y[es])], callbacks=[lgb.early_stopping(PATIENCE, verbose=False)], **kw)
    k2 = ["date", "ticker"]
    te = pr.loc[test, k2].assign(rv=pr.loc[test, "y"].to_numpy(), f=pred(m, X, off, test))
    ed = pr.loc[es, k2].assign(rv=pr.loc[es, "y"].to_numpy(), f_es=pred(m, X, off, es), step=Y)
    meta = {"year": Y, "n_fit": len(fit), "n_es": len(es), "n_test": len(test), "n_trees": int(m.booster_.num_trees()),
            "best_iteration": int(m.best_iteration_ or 0), "max_tp_fit": str(pr.loc[fit, "tp"].max().date()),
            "warnings": sorted({str(x.message) for x in w}), "cpu_s": time.process_time() - c0, "wall_s": time.time() - t0}
    return {"test": te, "es": ed, "meta": meta}


def code_of(*extra) -> str:
    return eng.code_sha(__file__, eng.__file__, core.__file__, post.__file__, *extra)


def run(cfg: str, spec: dict, h: int, seed: int, kind=None, years=wf.STEPS["dev"], save: bool = True, extra_code=()) -> dict:
    """Все шаги dev; файлы `<cfg>.h<h>.s<seed>.parquet`, `.es.s<seed>.parquet`, `.json` (готовый ряд не перезаписывается)."""
    pq, js = OUT / f"{cfg}.h{h}.s{seed}.parquet", OUT / f"{cfg}.h{h}.s{seed}.json"
    if save:
        keys.refuse_overwrite(pq, js)
    pr, X, y, off, valid, cols = matrix2(h, spec["feat"], spec.get("tgt", "ln"))
    parts = [fit_one(pr, X, y, off, valid, Y, spec, h, seed) for Y in years]
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    es = pd.concat([q["es"] for q in parts], ignore_index=True)
    if kind:
        fc = post.apply_k(kind, fc, es)
    meta = {"cfg": cfg, "h": h, "seed": seed, "spec": spec, "k": kind, "lightgbm": lgb.__version__, "n_features": len(cols),
            "code_sha": code_of(*extra_code), "scope": "dev", "data_sha": keys.data_sha(),
            "spec_sha": eng.spec_sha({**spec, "_k": kind}, h, (seed,)), "steps": [q["meta"] for q in parts],
            "cpu_s_total": sum(q["meta"]["cpu_s"] for q in parts)}
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        fc.to_parquet(pq)
        es.to_parquet(OUT / f"{cfg}.h{h}.es.s{seed}.parquet")
        js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))
    return {"fc": fc, "es": es, "meta": meta}


def eff_hp(spec: dict, h: int, Y: int) -> dict:
    """Эффективные HP шага Y: json диссертации, затем spec['hp'], затем hp_by_year[Y]."""
    p = {**core.load_params(h), **spec["hp"], **spec["hp_by_year"].get(str(Y), spec["hp_by_year"].get(Y, {}))}
    return p


RG = {
    "RG1": lambda p: {"min_child_samples": int(p["min_child_samples"]) * 2},
    "RG2": lambda p: {"min_child_samples": int(p["min_child_samples"]) * 4, "reg_lambda": 10.0},
    "RG3": lambda p: {"extra_trees": True, "min_child_samples": int(p["min_child_samples"]) * 2},
    "RG4": lambda p: {"num_leaves": max(4, int(round(int(p["num_leaves"]) / 2))), "min_child_samples": int(p["min_child_samples"]) * 2,
                      "learning_rate": float(p["learning_rate"]) * 0.5, "n_estimators": int(p["n_estimators"]) * 2},
}


def regularize(spec: dict, h: int, name: str) -> dict:
    """Спецификация с регуляризацией RG1…RG4: относительно эффективных HP каждого шага (hp_by_year по годам 2017–2021)."""
    out = {**spec, "hp_by_year": {}}
    for Y in range(2017, 2022):
        old = spec["hp_by_year"].get(str(Y), spec["hp_by_year"].get(Y, {}))
        out["hp_by_year"][str(Y)] = {**old, **RG[name](eff_hp(spec, h, Y))}
    return out
