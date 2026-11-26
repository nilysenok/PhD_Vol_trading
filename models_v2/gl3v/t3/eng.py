"""T3, цикл 1: движок конфигураций LightGBM (ступени S1…S5, K, S4, контроли). Scope dev; full — только через `full.py`.

Спецификация `spec`: boost gbdt|dart; feat diss|pit|pitds _ med|nan; split D (год t) | P (очистка по t⁺); esy 1|2; metric l2|qlike;
ntrees (dart, фиксированное n); refit None|1.0|1.1 (P); hp, hp_by_year {Y: {…}}; perm None|k (к2). HAR-J ни признаком, ни базой.
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import math
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t3 import core, keys, post

warnings.filterwarnings("ignore", message="X does not have valid feature names")
OUT = core.OUT
EPS, PATIENCE = core.EPS, core.PATIENCE
MIN_FIT_DAYS = 378  # 1,5 года по 252 сессии (S1d: короче — как S1a)
BASE = {"boost": "gbdt", "feat": "diss_med", "split": "D", "esy": 1, "metric": "l2", "ntrees": None,
        "refit": None, "hp": {}, "hp_by_year": {}, "perm": None}
_CACHE: dict = {}


def code_sha(*mods) -> str:
    """sha256 конкатенации файлов модулей (код, под которым считается конфигурация)."""
    h = hashlib.sha256()
    for m in mods:
        h.update(Path(m).read_bytes())
    return h.hexdigest()


def spec_sha(spec: dict, h: int, seeds=()) -> str:
    return hashlib.sha256(json.dumps([spec, h, list(seeds), core.load_params(h)] + [keys.data_sha()], sort_keys=True, default=str).encode()).hexdigest()


def mk(**kw) -> dict:
    s = json.loads(json.dumps(BASE))
    s.update(kw)
    return s


def matrix(h: int, feat: str, scope: str = "dev"):
    """(pr, X, ylog, cols) для горизонта h, набора признаков и scope (dev | full); кэш в процессе."""
    key = (h, feat, scope)
    if key in _CACHE:
        return _CACHE[key]
    kind, fill = feat.split("_")
    src = {"diss": "diss", "pit": "pit_v3", "pitds": "pit_v3"}[kind]
    ds = kind == "pitds"
    panel = data.load(scope, src, fill="median" if (src == "diss" and fill == "med") else None, days_since=ds)
    cols = data.feature_names(src, days_since=ds)
    if fill == "med" and src != "diss":
        data._median_fill(panel, cols)
    pr = data.pairs(panel, h, "O").reset_index(drop=True)
    core.assert_no_harj(cols)
    X = pr[cols].to_numpy(float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0) if fill == "med" else np.where(np.isfinite(X), X, np.nan)
    if scope == "dev": assert (pr["tp"].max() <= pd.Timestamp("2021-12-31")) and (pr["date"].max() <= pd.Timestamp("2021-12-31"))  # noqa: E701
    if scope != "dev": assert max(pr["tp"].max(), pr["date"].max()) <= data.CUT[scope]  # noqa: E701
    _CACHE.clear()
    _CACHE[key] = (pr, X, np.log(pr["y"].to_numpy(float) + EPS), cols)
    return _CACHE[key]


def perm_rows(pr: pd.DataFrame, k: int, block: int = 22) -> np.ndarray:
    """Индекс строк для к2: внутри каждой бумаги блоки по `block` строк переставляются (без np.roll, без выхода за бумагу)."""
    rng = np.random.default_rng(k)
    out = np.arange(len(pr))
    for _, ix in pr.groupby("ticker").indices.items():
        ix = np.sort(ix)
        blocks = [ix[i:i + block] for i in range(0, len(ix), block)]
        order = rng.permutation(len(blocks))
        new = np.concatenate([blocks[j] for j in order])
        out[ix] = new[: len(ix)]
    return out


def make_split(pr: pd.DataFrame, Y: int, spec: dict):
    """(fit, es, test, refit_idx) индексы; D — по году t; P — очистка по t⁺."""
    yr, tp = pr["date"].dt.year, pr["tp"]
    test = pr.index[yr == Y].to_numpy()
    if spec["split"] == "D":
        st = wf.split(pr, Y, mode="diss")
        fit, es = st.train, st.val
        if spec["esy"] == 2:
            f2 = pr.index[yr < Y - 2].to_numpy()
            if pr.loc[f2, "date"].nunique() >= MIN_FIT_DAYS:
                fit, es = f2, pr.index[(yr == Y - 2) | (yr == Y - 1)].to_numpy()
        return fit, es, test, None
    k = 2 if spec["esy"] == 2 else 1  # esy=2 в P-делении: ES-блок Y−2…Y−1, fit t⁺ ≤ 31.12.(Y−3); короткий fit — как k=1
    fit = wf.split(pr, Y, skip_years=k, mode="purged").train
    if k == 2 and pr.loc[fit, "date"].nunique() < MIN_FIT_DAYS:
        k, fit = 1, wf.split(pr, Y, skip_years=1, mode="purged").train
    ref = wf.split(pr, Y, mode="purged").train
    es = pr.index[(yr >= Y - k) & (yr <= Y - 1) & (tp <= pd.Timestamp(Y - 1, 12, 31))].to_numpy()
    assert not set(fit) & set(es) and set(es) <= set(ref) and tp[fit].max() <= pd.Timestamp(Y - 1 - k, 12, 31)
    return fit, es, test, ref


def qlike_eval(y_true, y_pred):
    d = np.clip(np.asarray(y_true) - np.asarray(y_pred), -50, 50)
    return "qlike", float(np.mean(np.exp(d) - d - 1.0)), False


def _params(spec: dict, h: int, seed: int, Y: int, n=None) -> dict:
    p = core.make_params(h, spec["boost"], seed)
    p.update(spec["hp"])
    p.update(spec["hp_by_year"].get(str(Y), spec["hp_by_year"].get(Y, {})))
    if n is not None:
        p["n_estimators"] = int(n)
    if spec["metric"] == "qlike":
        p["metric"] = "None"
    return p


def _pred(m, X, idx, n=None):
    kw = {} if n is None else {"num_iteration": int(n)}
    return np.clip(np.exp(m.predict(X[idx], **kw)), EPS, None)


def fit_one(pr, X, y, Y, spec, h, seed) -> dict:
    """Одно обучение шага Y: прогноз теста, прогноз ES-блока (модель без дообучения), метаданные."""
    fit, es, test, ref = make_split(pr, Y, spec)
    t0, c0 = time.time(), time.process_time()
    warn, extra = [], {}
    if spec["ntrees"]:  # S1e: dart, n из сетки по QLIKE на ES-блоке (отдельное обучение на каждое n)
        best = None
        for n in spec["ntrees"]:
            m = lgb.LGBMRegressor(**_params(spec, h, seed, Y, n)).fit(X[fit], y[fit])
            q = float(np.mean(qlike_eval(y[es], np.log(_pred(m, X, es)))[1]))
            extra[f"qlike_n{n}"] = q
            if best is None or q < best[0]:
                best = (q, n, m)
        _, nsel, m = best
        extra["n_selected"] = int(nsel)
    else:
        p = _params(spec, h, seed, Y)
        kw = {"eval_metric": qlike_eval} if spec["metric"] == "qlike" else {}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = lgb.LGBMRegressor(**p).fit(X[fit], y[fit], eval_set=[(X[es], y[es])],
                                           callbacks=[lgb.early_stopping(PATIENCE, verbose=False)], **kw)
        warn = sorted({str(x.message) for x in w})
    bi = int(m.best_iteration_ or 0)
    f_es = _pred(m, X, es)
    if spec["refit"]:
        n = max(1, math.ceil(spec["refit"] * bi - 1e-9))
        p2 = _params(spec, h, seed, Y, n)
        assert tp_ok(pr, ref, Y)
        m2 = lgb.LGBMRegressor(**p2).fit(X[ref], y[ref])
        f_te, extra["refit_n"] = _pred(m2, X, test), n
    else:
        f_te = _pred(m, X, test)
    keys = ["date", "ticker"]
    te = pr.loc[test, keys].assign(rv=pr.loc[test, "y"].to_numpy(), f=f_te)
    esd = pr.loc[es, keys].assign(rv=pr.loc[es, "y"].to_numpy(), f_es=f_es, step=Y)
    meta = {"year": Y, "n_fit": len(fit), "n_es": len(es), "n_test": len(test), "n_trees": int(m.booster_.num_trees()),
            "best_iteration": bi, "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "warnings": warn,
            "cpu_s": time.process_time() - c0, "wall_s": time.time() - t0, **extra}
    return {"test": te, "es": esd, "meta": meta}


def tp_ok(pr, ref, Y) -> bool:
    return bool(pr.loc[ref, "tp"].max() <= pd.Timestamp(Y - 1, 12, 31))


def run(cfg: str, spec: dict, h: int, seed: int, years=wf.STEPS["dev"], save: bool = True, kind=None, scope: str = "dev") -> dict:
    """Все шаги scope; save — файлы `<cfg>.h<h>.s<seed>.parquet`, `.es.s<seed>.parquet`, `.json` (готовый ряд не перезаписывается); kind — поправка K к прогнозу теста."""
    pq, js = OUT / f"{cfg}.h{h}.s{seed}.parquet", OUT / f"{cfg}.h{h}.s{seed}.json"
    if save:
        keys.refuse_overwrite(pq, js)
    pr, X, y, cols = matrix(h, spec["feat"]) if scope == "dev" else matrix(h, spec["feat"], scope)
    if spec["perm"]:
        X = X[perm_rows(pr, int(spec["perm"]))]
    parts = [fit_one(pr, X, y, Y, spec, h, seed) for Y in years]
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    es = pd.concat([q["es"] for q in parts], ignore_index=True)
    if kind:
        fc = post.apply_k(kind, fc, es)
    meta = {"cfg": cfg, "h": h, "seed": seed, "spec": spec, "k": kind, "lightgbm": lgb.__version__, "n_features": len(cols),
            "code_sha": code_sha(__file__, core.__file__, post.__file__), "scope": scope, "data_sha": keys.data_sha(),
            "spec_sha": spec_sha({**spec, "_k": kind}, h, (seed,)), "steps": [q["meta"] for q in parts],
            "cpu_s_total": sum(q["meta"]["cpu_s"] for q in parts)}
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        fc.to_parquet(pq)
        es.to_parquet(OUT / f"{cfg}.h{h}.es.s{seed}.parquet")
        js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))
    return {"fc": fc, "es": es, "meta": meta}
