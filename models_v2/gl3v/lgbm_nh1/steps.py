"""Шаги обучения h1 на виде опоры: цепочка — закрытый `lgbm_h1f.pipe.chain` (он принимает `y`, `off`, `valid`), TR — тонкая обёртка шага (`t3c10.fit.fit_step` не принимает смещение и маску).

`tr_step` — копия `fit_step` с тремя отличиями: (1) прогноз `exp(деревья + off)`; (2) строки без опоры исключены из первой и финальной модели; (3) ES-блок и тест без опоры — отказ.
Без опоры (`off = 0`, `valid` = все) обёртка равна `fit_step` побитно — доказывается гейтом `--dev-equal`. Все утверждения границ шага — прежние.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pickle
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1a import guard
from models_v2.gl3v.lgbm_h1b import tr as w1b
from models_v2.gl3v.lgbm_h1f import pipe
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.t3c10 import fit as t3fit


def _pred(m, X, off, idx) -> np.ndarray:
    return np.clip(np.exp(m.predict(X[idx]) + off[idx]), core.EPS, None)


def tr_step(pr, X, y, off, valid, Y: int, spec: dict, seed: int, refit: bool, h: int = 1) -> dict:
    fit, es, test, ref = eng.make_split(pr, Y, spec)
    cut = pd.Timestamp(Y - 1, 12, 31)
    if not (valid[es].all() and valid[test].all()):
        raise ValueError("строка ES-блока или теста без опоры")
    fit = fit[valid[fit]]
    assert not np.intersect1d(fit, es).size, "блок ES в обучении первой модели (№ 99)"
    assert pr.loc[fit, "tp"].max() <= pd.Timestamp(Y - 2, 12, 31), "первая модель: обучение с t⁺ после 31.12.(Y−2)"
    assert (pr.loc[test, "date"].dt.year == Y).all() and pr.loc[es, "tp"].max() <= cut, "тест не год Y или блок ES не закрыт к 31.12.(Y−1)"
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y)).fit(X[fit], y[fit], eval_set=[(X[es], y[es])],
                                                                   callbacks=[lgb.early_stopping(core.PATIENCE, verbose=False)])
    bi = int(m.best_iteration_ or 0)
    meta = {"year": Y, "n_fit": len(fit), "n_es": len(es), "n_test": len(test), "best_iteration": bi, "n_trees_es": int(m.booster_.num_trees()),
            "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "warnings": sorted({str(x.message) for x in w})}
    mf = m
    if refit:
        ref = ref[valid[ref]]
        assert pr.loc[ref, "tp"].max() <= cut, "финальная модель: пара с t⁺ > 31.12.(Y−1) («год Y» в обучении)"
        assert set(es) <= set(ref) and len(ref) == int(((pr["tp"] <= cut) & valid).sum()), "финальная модель обязана включать все закрытые пары с опорой (№ 100)"
        mf = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y, max(1, bi))).fit(X[ref], y[ref])
        assert mf.booster_.num_trees() == max(1, bi), "число деревьев финальной модели ≠ best_iteration"
        meta |= {"n_ref": len(ref), "max_tp_ref": str(pr.loc[ref, "tp"].max().date())}
    k2 = ["date", "ticker"]
    te = pr.loc[test, k2].assign(rv=pr.loc[test, "y"].to_numpy(), f=_pred(mf, X, off, test))
    ed = pr.loc[es, k2].assign(rv=pr.loc[es, "y"].to_numpy(), f_es=_pred(m, X, off, es), step=Y)
    return {"test": te, "es": ed, "meta": meta | {"n_trees": int(mf.booster_.num_trees()), "fit_sec": round(time.time() - t0, 3)}}


def tr(inp: tuple, X: np.ndarray, sp: dict, seed: int, threads: int, years: tuple, refit: bool = True) -> tuple:
    """(прогноз теста с t⁺, прогноз ES-блока, мета): как `lgbm_h1f.pipe.tr`; `refit=False` — без дообучения (первая модель; прогон теста 2019)."""
    pr, _, y, off, valid, _ = inp
    sp = {**sp, "hp": {**sp["hp"], "n_jobs": threads}}
    parts = []
    for Y in years:
        fit, es, test, ref = eng.make_split(pr, Y, sp)
        bad = w1b.split_problems(pr, fit, es, ref, test, Y)
        if bad:
            raise guard.DevError(f"шаг {Y}: {bad}")
        parts.append(tr_step(pr, X, y, off, valid, Y, sp, seed, refit))
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    es_df = pd.concat([q["es"] for q in parts], ignore_index=True)
    fc = fc.merge(pr[["date", "ticker", "tp"]], on=["date", "ticker"], how="left", validate="one_to_one")
    return fc, es_df, [q["meta"] for q in parts]


def _unit(cache: Path | None, key: str, name: str, fn):
    """Единица (зерно × звено): из кэша (ключ = sha кода и входов) или обучением; запись атомарна, обрыв продолжается повтором команды."""
    f = None if cache is None else Path(cache) / f"{name}.pkl"
    if f is not None and f.exists():
        d = pickle.loads(f.read_bytes())
        if d["key"] != key:
            raise RuntimeError(f"{f}: кэш другого кода или входов; удалить каталог {f.parent}")
        return d["res"]
    res = fn()
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.with_suffix(".tmp").write_bytes(pickle.dumps({"key": key, "res": res}))
        os.replace(f.with_suffix(".tmp"), f)
    return res


def run(inp: tuple, X: np.ndarray, sp: dict, years: tuple, threads: int = 3, refit: bool = True, cache: Path | None = None, key: str = "") -> dict:
    """Все ряды вида по зёрнам, как `lgbm_h1f.pipe.run`: chain (K1p), tr_raw, tr_es, tr_k1p, ens, meta."""
    out = {k: {} for k in ("chain", "tr_raw", "tr_es")}
    out["meta"] = {}
    for s in (42, 43, 44):
        (out["chain"][s], m1) = _unit(cache, key, f"s{s}.chain", lambda s=s: pipe.chain(inp, X, sp, s, threads, years))
        (out["tr_raw"][s], out["tr_es"][s], m2) = _unit(cache, key, f"s{s}.tr", lambda s=s: tr(inp, X, sp, s, threads, years, refit))
        out["meta"][s] = {"chain": m1, "tr": m2}
    out.update(pipe.combine(out["chain"], out["tr_raw"], out["tr_es"]))
    return out
