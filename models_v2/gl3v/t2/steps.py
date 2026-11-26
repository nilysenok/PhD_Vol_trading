"""Обучение XGBoost одним потоком и шаг скользящего контроля по спецификации Spec (карточка 3.0–3.1)."""
from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from models_v2.gl3v.t2 import core
from models_v2.gl3v.t2.spec import H0, Spec

OUT = core.ROOT / "data/regen/gl3v/T2"
CACHE = OUT / "cache"
BASE = {"tree_method": "hist", "max_bin": 256, "n_jobs": 1, "verbosity": 0}
DROP = ("n_estimators", "early_stopping_rounds", "n_jobs", "random_state", "verbosity", "tree_method", "max_bin")
PATIENCE, CAP = 50, 1000


@functools.lru_cache(maxsize=None)
def code_sha() -> str:
    """sha кода t2, от которого зависят ряд и решение (core, spec, ctx, steps, level, search, ctrl, rule, chain, extras, store,
    report; № 213), взятый один раз при старте процесса: правки файлов во время счёта ключей не меняют; правка после
    регистрации = новый sha = новая строка реестра."""
    import hashlib as _h
    h = _h.sha256()
    for n in ("core", "spec", "ctx", "steps", "level", "search", "ctrl", "rule", "chain", "extras", "store", "report"):
        f = Path(__file__).parent / f"{n}.py"
        if f.exists():
            h.update(n.encode() + f.read_bytes())
    return h.hexdigest()


def hp_json(h: int) -> dict:
    p = json.loads(Path(str(core.PARAMS_JSON).format(h=h)).read_text())
    return {k: v for k, v in p.items() if k not in DROP}


def json_cap(h: int) -> int:
    return int(json.loads(Path(str(core.PARAMS_JSON).format(h=h)).read_text())["n_estimators"])


def hp_table_path(ref: str, h: int) -> Path:
    return OUT / f"hp_{ref}_h{h}.json"


def hp_for(sp: Spec, h: int, Y: int) -> dict:
    if sp.hp == "json":
        return hp_json(h)
    if sp.hp == "h0":
        return dict(H0)
    return json.loads(hp_table_path(sp.hp_ref, h).read_text())[str(Y)]["hp"]


def make(hp: dict, seed: int, n: int, es: bool) -> xgb.XGBRegressor:
    kw = {**BASE, **hp, "random_state": int(seed), "n_estimators": int(n)}
    if es:
        kw["early_stopping_rounds"] = PATIENCE
    return xgb.XGBRegressor(**kw)


def fit_es(X, y, tr, va, hp, seed, cap):
    """ES patience 50 по rmse на ln-шкале; возвращает (модель, число деревьев = best_iteration + 1, best_score)."""
    m = make(hp, seed, cap, True)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    return m, int(m.best_iteration) + 1, float(m.best_score)


def fit_n(X, y, tr, hp, seed, n):
    m = make(hp, seed, n, False)
    m.fit(X[tr], y[tr], verbose=False)
    return m


def predict(m, X, idx, n) -> np.ndarray:
    """ln-прогноз по деревьям 0…n−1 (iteration_range=(0, n), D-3)."""
    return m.predict(X[idx], iteration_range=(0, int(n)))


def es_best(curve, patience: int = PATIENCE) -> int:
    """best_iteration по полной кривой так же, как xgboost.EarlyStopping (строгое улучшение, остановка при t − best ≥ patience)."""
    best, bv = 0, curve[0]
    for t in range(1, len(curve)):
        if curve[t] < bv:
            best, bv = t, curve[t]
        elif t - best >= patience:
            break
    return best


def curve_block(ctx, sp: Spec, b: int, hp: dict, seed: int) -> np.ndarray:
    """Кривая rmse (ln-шкала) блока b на 1000 деревьях без ранней остановки; кэш на диске (Д5: ключ — хэш входов, HP, seed, кода)."""
    t, valid = ctx.target(sp.target)
    key = hashlib.sha256(json.dumps([ctx.key, sp.target, b, hp, seed, CAP, code_sha()], sort_keys=True).encode()).hexdigest()
    f = CACHE / f"curve_{key}.npy"
    if f.exists():
        return np.load(f)
    tr, va = ctx.block(b, valid)
    m = make(hp, seed, CAP, False)
    m.fit(ctx.X[tr], t[tr], eval_set=[(ctx.X[va], t[va])], verbose=False)
    c = np.asarray(m.evals_result()["validation_0"]["rmse"], dtype=float)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, c)
    return c


def trees_blocks(ctx, sp: Spec, Y: int, hp: dict, seed: int) -> int:
    """X3a (медиана best_iteration+1 по блокам) или X3b (argmin средней по блокам кривой rmse)."""
    cs = [curve_block(ctx, sp, b, hp, seed) for b in ctx.blocks(Y)]
    if sp.trees == "blk_med":
        return int(np.floor(np.median([es_best(c) + 1 for c in cs]) + 0.5))
    return int(np.argmin(np.mean(cs, axis=0))) + 1


def step(ctx, sp: Spec, Y: int, seed: int, hp: dict | None = None, n_fixed: int | None = None) -> dict:
    """Один шаг Y: F0 на строках года Y. n_fixed — число деревьев задано (К-b), ES не запускается."""
    h = ctx.h
    hp = hp if hp is not None else hp_for(sp, h, Y)
    t, valid = ctx.target(sp.target)
    te = ctx.test(Y, valid if sp.target == "rel" else np.ones(ctx.n, dtype=bool))  # rel: нужен rv_m0 у каждой тестовой строки
    cap = json_cap(h) if sp.trees == "es_json" else CAP
    tr, va = ctx.diss(Y, valid) if sp.split == "diss" else ctx.block(Y - 1, valid)
    if n_fixed is not None:
        n = n_fixed
    elif sp.trees.startswith("blk"):
        n = trees_blocks(ctx, sp, Y, hp, seed)
    else:
        m, n, _ = fit_es(ctx.X, t, tr, va, hp, seed, cap)
        if sp.split != "p0":
            return {"idx": te, "F0": ctx.back(sp.target, predict(m, ctx.X, te, n), te), "n": n, "hp": hp}
    allp = ctx.full(Y, valid) if sp.split == "p0" else tr
    m = fit_n(ctx.X, t, allp, hp, seed, n)
    return {"idx": te, "F0": ctx.back(sp.target, predict(m, ctx.X, te, n), te), "n": n, "hp": hp}


def run_config(ctx, sp: Spec, seed: int, years=None) -> pd.DataFrame:
    """Все шаги dev: таблица (date, ticker, step, y, F0, F, trees, seed); F = F0 (уровень — см. level.py)."""
    fr = []
    for Y in (years or core.YEARS):
        r = step(ctx, sp, Y, seed)
        i = r["idx"]
        fr.append(pd.DataFrame({"date": ctx.date[i], "ticker": ctx.ticker[i], "step": Y, "y": ctx.y[i],
                                "F0": r["F0"], "F": r["F0"], "trees": r["n"], "seed": seed}))
    return pd.concat(fr, ignore_index=True)
