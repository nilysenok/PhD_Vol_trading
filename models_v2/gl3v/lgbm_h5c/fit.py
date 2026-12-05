"""Обучение шагов листа: общая модель (с маской IRAO, признаками h1, init_score от HAR), модели по бумагам, HAR без бустинга; сохранение по шагам и возобновление.

Общая модель без маски и без добавок делает ровно вызов `upr8.gbm.lgb_fit_model`: `LGBMRegressor(**lgb_params(...)).fit(X[fit], y[fit])` (известный ответ — воспроизведение GF175 побитно).
Шаг = (конфигурация, зерно, якорь): файл `<id>.h5.s<зерно>.a<якорь>.<ключ12>.parquet` + `.json` (пути и запись — `lgbm_h5b.train`, без правки). Ключ (Д5) = хэш кода, входов и конфигурации.
Потоков LightGBM 2. Готовый шаг не перезаписывается.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import train as T5
from models_v2.gl3v.lgbm_h5c import har, inputs, spec
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.t3s4 import fit as lf
from models_v2.gl3v.upr8 import gbm

HERE = Path(__file__).resolve().parent


def code_sha() -> str:
    h = hashlib.sha256(T5.code_sha().encode())
    for n in ("spec.py", "inputs.py", "har.py", "fit.py"):
        h.update(hashlib.sha256((HERE / n).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def key_of(cfg: spec.Config, seed: int, A: int, dsha: str, code: str | None = None) -> str:
    body = json.dumps({"cfg": cfg.__dict__, "seed": seed, "anchor": A, "n": T5.spec.N_TREES, "tick": [spec.TICK_LEAVES, spec.TICK_MIN_MCS], "lag": spec.LAG}, sort_keys=True, default=str)
    return hashlib.sha256(f"{body}|{code or code_sha()}|{dsha}".encode()).hexdigest()


def fit_rows(pr: pd.DataFrame, A: int, sp: dict, excl: np.ndarray) -> tuple:
    """(обучающие строки якоря A (P-деление) без задетых пар, число снятых); excl — булева маска строк pr (пустая — как у GF175); утверждения о t⁺ (№ 228, № 99)."""
    fit, es, _, _ = eng.make_split(pr, A, sp)
    assert pr.loc[fit, "tp"].max() <= pd.Timestamp(A - 1, 12, 31), "обучение с t⁺ после якоря (№ 228)"
    assert not np.intersect1d(fit, es).size, "блок ES не входит в обучение (№ 99)"
    keep = fit[~excl[fit]]
    return keep, int(len(fit) - len(keep))


def params(sp: dict, seed: int, A: int) -> dict:
    return gbm.lgb_params(sp, seed, A, T5.spec.N_TREES, T5.lgb_cfg())


def fit_pool(X, y, fit, p: dict, H=None) -> lgb.LGBMRegressor:
    """Общая модель; H — начальное приближение (ln) обучающих строк: деревья учат остаток."""
    kw = {} if H is None else {"init_score": H[fit]}
    m = lgb.LGBMRegressor(**p).fit(X[fit], y[fit], **kw)
    assert m.booster_.num_trees() == T5.spec.N_TREES, "число деревьев не равно заданному"
    return m


def fit_tick(pr, X, y, fit, p: dict) -> dict:
    """{бумага: модель}: строки своей бумаги; листьев TICK_LEAVES, min_child_samples = max(TICK_MIN_MCS, round(m0·n_бумаги/n_всех)) (правило H5-22)."""
    tk, out = pr["ticker"].to_numpy(), {}
    for t in sorted(set(tk)):
        rows = fit[tk[fit] == t]
        q = {**p, "num_leaves": spec.TICK_LEAVES, "min_child_samples": max(spec.TICK_MIN_MCS, round(p["min_child_samples"] * len(rows) / len(fit)))}
        out[t] = lgb.LGBMRegressor(**q).fit(X[rows], y[rows])
    return out


def predict(m, X, te, H=None) -> np.ndarray:
    z = m.predict(X[te]) if m is not None else 0.0
    return np.clip(np.exp(z if H is None else z + H[te]), core.EPS, None)


def predict_tick(models: dict, pr, X, te, foreign: bool) -> np.ndarray:
    out, tk = np.empty(len(te)), pr["ticker"].to_numpy()[te]
    for t in models:
        k = tk == t
        out[k] = predict(models[inputs.neighbor(t) if foreign else t], X, te[k])
    return out


def step(cfg: spec.Config, w: inputs.World, X: np.ndarray, Zh, excl: np.ndarray, A: int, seed: int) -> dict:
    """Шаг (конфигурация, зерно, якорь): {'test': кадр date, ticker, rv, tp, f[, f_foreign]; 'meta'}."""
    pr, y, sp, t0 = w.pr, w.y, T5.gf_spec(), time.time()
    fit, removed = fit_rows(pr, A, sp, excl if cfg.excl else np.zeros(len(pr), bool))
    p, H, models, m = params(sp, seed, A), None, None, None
    if cfg.init:
        H = har.init_score(pr, Zh, y, fit, foreign=cfg.control == "F")
    if cfg.kind == "pool":
        m = fit_pool(X, y, fit, p, H)
    elif cfg.kind == "tick":
        models = fit_tick(pr, X, y, fit, p)
    parts = []
    for Y in spec.YEARS:
        if f3.model_year(Y, T5.spec.REFIT) != A:
            continue
        te = pr.index[pr["date"].dt.year == Y].to_numpy()
        d = pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), tp=pr.loc[te, "tp"].to_numpy())
        d["f"] = predict_tick(models, pr, X, te, False) if models else predict(m, X, te, H)
        if models:
            d["f_foreign"] = predict_tick(models, pr, X, te, True)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    if not all(np.isfinite(df[c]).all() and (df[c] > 0).all() for c in df.columns if c.startswith("f")):
        raise SystemExit(f"отказ: непригодный прогноз {cfg.id}, якорь {A}, зерно {seed}")
    nm = len(models) if models else int(m is not None)
    leaves = sum(f3.leaves(q) for q in models.values()) if models else (f3.leaves(m) if m is not None else 0)
    meta = {"anchor": A, "seed": seed, "n_fit": int(len(fit)), "n_excluded": removed, "n_models": nm, "n_trees": T5.spec.N_TREES * nm,
            "leaves": int(leaves), "n_inputs": int(X.shape[1]), "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "n_nan": int(np.isnan(X).sum()), "fit_sec": round(time.time() - t0, 3),
            "n_jobs": lf.NJOBS, "lightgbm": lgb.__version__}
    return {"test": df, "meta": meta}


def matrices(cfg: spec.Config, w: inputs.World) -> tuple:
    """(X, Z HAR | None, маска IRAO): X — 15 входов GF175 + добавленные столбцы h1 (по дате d), пустые остаются пустыми."""
    X = w.X15 if not cfg.extra else np.column_stack([w.X15, inputs.extra_matrix(w.pr, w.F, cfg.extra, cfg.control)])
    return X, (har.design(w.pr, w.P) if cfg.init else None), inputs.defect_mask(w.pr)


def run_config(cfg_id: str, paths, budget_s: float, out=spec.OUT, w: inputs.World | None = None) -> tuple:
    """Обучает недостающие шаги в пределах бюджета: (готово, всего, секунд)."""
    cfg, t0 = spec.CONFIGS[cfg_id], time.time()
    w = w or inputs.world(paths)
    X, Zh, excl = matrices(cfg, w)
    dsha, code, done, last = inputs.sha_files(paths), code_sha(), 0, 0.0
    for seed in spec.SEEDS:
        for A in spec.ANCHORS:
            key = key_of(cfg, seed, A, dsha, code)
            if T5.have(cfg_id, seed, A, key, out):
                done += 1
                continue
            if time.time() - t0 + last > budget_s:
                continue
            t1 = time.time()
            T5.save(step(cfg, w, X, Zh, excl, A, seed), cfg_id, key, dsha, code, out)
            last, done = time.time() - t1, done + 1
            print(f"{cfg_id} seed={seed} anchor={A} готов за {last:.1f} с", flush=True)
    return done, len(spec.SEEDS) * len(spec.ANCHORS), time.time() - t0


def load_raw(cfg_id: str, paths, out=spec.OUT) -> tuple:
    """(кадры зёрен date, ticker, rv, tp, f; мета шагов). «H5-22.F» — столбец f_foreign шагов H5-22. Нет шага с текущим ключом — отказ."""
    src = "H5-22" if cfg_id == "H5-22.F" else cfg_id
    cfg, dsha, code, frames, metas = spec.CONFIGS[src], inputs.sha_files(paths), code_sha(), [], []
    for seed in spec.SEEDS:
        parts = []
        for A in spec.ANCHORS:
            key = key_of(cfg, seed, A, dsha, code)
            if not T5.have(src, seed, A, key, out):
                raise SystemExit(f"отказ: нет шага {src} seed={seed} якорь {A} с текущим ключом — обучить командой --fit {src}")
            d = pd.read_parquet(T5.path_of(src, seed, A, key, "parquet", out))
            parts.append(d.drop(columns="f").rename(columns={"f_foreign": "f"}) if cfg_id == "H5-22.F" else d)
            metas.append(json.loads(T5.path_of(src, seed, A, key, "json", out).read_text()))
        d = pd.concat(parts, ignore_index=True)
        if d["date"].max() > spec.CUT or d["tp"].max() > spec.CUT:
            raise SystemExit(f"отказ: ряд {cfg_id} seed={seed} содержит дату или t⁺ позже {spec.CUT.date()}")
        frames.append(d[["date", "ticker", "rv", "tp", "f"]].sort_values(["date", "ticker"]).reset_index(drop=True))
    return frames, metas


def status(paths, out=spec.OUT) -> tuple:
    """(строки по конфигурациям, моделей бустинга готово, устаревших файлов)."""
    dsha, code, rows, total, stale = inputs.sha_files(paths), code_sha(), [], 0, 0
    for cid, cfg in spec.CONFIGS.items():
        ks = [(s, A, key_of(cfg, s, A, dsha, code)) for s in spec.SEEDS for A in spec.ANCHORS]
        ok = [json.loads(T5.path_of(cid, s, A, k, "json", out).read_text()) for s, A, k in ks if T5.have(cid, s, A, k, out)]
        st = len(list(Path(out).glob(f"{cid}.h5.s*.a*.json"))) - len(ok) if Path(out).exists() else 0
        nm = sum(m["n_models"] for m in ok) if cfg.kind != "har" else 0
        rows.append({"id": cid, "done": len(ok), "of": 9, "models": nm, "stale": st, "fit_sec": round(sum(m["fit_sec"] for m in ok), 2), "n_inputs": ok[0]["n_inputs"] if ok else None})
        total, stale = total + nm, stale + st
    return rows, total, stale
