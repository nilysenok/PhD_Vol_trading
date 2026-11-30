"""T3, цикл C11: движок обучения шага. Один код для h22 (NOES: n фиксировано, без остановки) и h1 (RG4: ES по блоку Y−1, K1p вне).

Опции `Cfg`: mono — монотонность +1 по столбцам уровня RV (`t3c7.fit.MONO`); ew — равные веса бумаг (вес = 1/n пар бумаги в строках обучения шага, среднее 1; ES-блок — свои веса по своим счётчикам);
ql — прямая QLIKE: L = r − ln r − 1, r = exp(y − f), цель центрирована взвешенным средним обучения (b), прогноз F = exp(f + b); refit (h1) — финальная модель на всех закрытых парах t⁺ ≤ 31.12.(Y−1), n = best_iteration.
Без опций код равен `T3c3.NOES` (h22) и `T3c2.RG4` до K1p (h1) побитно. Закрытые `t3.*` только импортируются. После регистрации файл не правится.
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.t3 import c2core, core, eng, keys
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c5 import fit as f5
from models_v2.gl3v.t3c7 import fit as f7
from models_v2.gl3v.t3c11 import spec as S

warnings.filterwarnings("ignore", message="X does not have valid feature names")


def spec_of(h: int, scope: str = "dev") -> dict:
    """h22: спецификация NOES (одна для dev и full); h1: RG4 (`chain_h1.json`), на full шаги ≥ 2022 — медиана выборов 2018–2021 (`hp_ext`, как у `T3c5.RG4f`)."""
    if h == 22:
        sp = f3.noes_spec()
        assert sp["ntrees"] == [core.load_params(22)["n_estimators"]]
        return sp
    sp = json.loads(S.CHAIN1.read_text())["spec"]
    return f5.hp_ext(sp) if scope == "full" else sp


def ew_weights(pr: pd.DataFrame, idx) -> np.ndarray:
    """Равные веса бумаг: w = N / (T · n_i) по строкам `idx` (N строк, T бумаг, n_i строк бумаги i в `idx`); среднее веса по `idx` = 1. Только строки `idx` (никаких будущих счётчиков)."""
    tk = pr["ticker"].to_numpy()[np.asarray(idx)]
    cnt = pd.Series(tk).map(pd.Series(tk).value_counts()).to_numpy(float)
    return len(tk) / (len(np.unique(tk)) * cnt)


def qlike_obj(clip: float = S.QCLIP):
    """grad/hess QLIKE по f = ln F при цели y = ln RV: L = r − ln r − 1, r = exp(y − f); dL/df = 1 − r, d²L/df² = r; веса умножают оба."""
    def obj(y, f, w=None):
        r = np.exp(np.clip(np.asarray(y) - np.asarray(f), -clip, clip))
        g, h = 1.0 - r, r
        return (g, h) if w is None else (g * w, h * w)
    return obj


def qlike_metric(y, f, w=None):
    """Метрика ES: средний (взвешенный) QLIKE по ln-прогнозу; меньше — лучше."""
    d = np.clip(np.asarray(y) - np.asarray(f), -50, 50)
    return "qlike", float(np.average(np.exp(d) - d - 1.0, weights=w)), False


def leaves(m) -> int:
    return int(sum(t["num_leaves"] for t in m.booster_.dump_model()["tree_info"]))


def train(pr, X, y, idx, params: dict, cfg: S.Cfg, cols, es=None):
    """(модель, смещение b): обучение на строках idx; es — блок ранней остановки (не в обучении). b = 0 без QLIKE."""
    idx = np.asarray(idx)
    w = ew_weights(pr, idx) if cfg.ew else None
    b = float(np.average(y[idx], weights=w)) if cfg.ql else 0.0
    yv, p, kw = y - b, dict(params), {}
    if cfg.mono:
        p["monotone_constraints"] = f7.mono_vector(cols)
    if cfg.ql:
        p.update(objective=qlike_obj(), max_delta_step=S.MAX_STEP)
    if es is not None:
        kw = {"eval_set": [(X[es], yv[es])], "callbacks": [lgb.early_stopping(core.PATIENCE, verbose=False)]}
        if cfg.ew:
            kw["eval_sample_weight"] = [ew_weights(pr, es)]
        if cfg.ql:
            p["metric"] = "None"
            kw["eval_metric"] = qlike_metric
    return lgb.LGBMRegressor(**p).fit(X[idx], yv[idx], sample_weight=w, **kw), b


def predict(m, b: float, X, idx) -> np.ndarray:
    return np.clip(np.exp(m.predict(X[idx]) + b), core.EPS, None)


def fit_step(pr, X, y, Y: int, spec: dict, seed: int, cfg: S.Cfg, cols) -> dict:
    """Шаг Y: прогноз теста (год Y), прогноз ES-блока первой моделью (h1), метаданные. Утверждения — границы PIT и состав обучения (№ 99, № 100, № 228, «год Y»)."""
    h = cfg.h
    fit, es, test, ref = eng.make_split(pr, Y, spec)
    cut, cut2 = pd.Timestamp(Y - 1, 12, 31), pd.Timestamp(Y - 2, 12, 31)
    use_es = spec["ntrees"] is None
    assert not (cfg.refit and not use_es), "год Y−1 в обучении — только h1 (на h22 разрушает 2020, C10H22)"
    assert (pr.loc[test, "date"].dt.year == Y).all() and not np.intersect1d(ref, test).size, "тест не год Y или пары года Y в обучении"
    assert pr.loc[fit, "tp"].max() <= cut2, "первая модель: обучение с t⁺ после 31.12.(Y−2) (эмбарго h, № 228)"
    assert not np.intersect1d(fit, es).size, "блок ES в обучении первой модели (№ 99)"
    assert pr.loc[es, "tp"].max() <= cut, "блок ES не закрыт к 31.12.(Y−1)"
    t0 = time.time()
    n = None if use_es else int(spec["ntrees"][0])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m, b = train(pr, X, y, fit, eng._params(spec, h, seed, Y, n), cfg, cols, es if use_es else None)
    bi = int(m.best_iteration_ or 0)
    meta = {"year": Y, "n_fit": len(fit), "n_es": len(es) if use_es else 0, "n_test": len(test), "best_iteration": bi, "n_trees_es": int(m.booster_.num_trees()), "b": b,
            "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "warnings": sorted({str(x.message) for x in w})}
    mf, bf = m, b
    if cfg.refit:
        assert pr.loc[ref, "tp"].max() <= cut, "финальная модель: пара с t⁺ > 31.12.(Y−1) («год Y» в обучении)"
        assert set(es) <= set(ref) and len(ref) == int((pr["tp"] <= cut).sum()), "финальная модель обязана включать все закрытые пары (№ 100)"
        mf, bf = train(pr, X, y, ref, eng._params(spec, h, seed, Y, max(1, bi)), cfg, cols, None)
        assert mf.booster_.num_trees() == max(1, bi), "число деревьев финальной модели ≠ best_iteration"
        meta |= {"n_ref": len(ref), "max_tp_ref": str(pr.loc[ref, "tp"].max().date()), "b_final": bf}
    elif not use_es:
        assert 1 <= m.booster_.num_trees() <= n, "число деревьев вне [1, n_json]"
    k2 = ["date", "ticker"]
    te = pr.loc[test, k2].assign(rv=pr.loc[test, "y"].to_numpy(), f=predict(mf, bf, X, test))
    ed = pr.loc[es, k2].assign(rv=pr.loc[es, "y"].to_numpy(), f_es=predict(m, b, X, es), step=Y) if use_es else None
    return {"test": te, "es": ed, "meta": meta | {"n_trees": int(mf.booster_.num_trees()), "leaves": leaves(mf), "fit_sec": round(time.time() - t0, 3)}}


def forecast(cfg: S.Cfg, seed: int, scope: str, years=None, mat=None, perm=None) -> tuple:
    """(прогноз теста, прогноз ES или None, мета шагов, имена признаков). `mat` — результат `c2core.matrix2`; perm — блочная перестановка строк признаков (контроль к2)."""
    spec = spec_of(cfg.h, scope)
    pr, X, y, _, _, cols = mat or c2core.matrix2(cfg.h, spec["feat"], "ln", scope)
    if perm:
        X = X[eng.perm_rows(pr, int(perm))]
    parts = [fit_step(pr, X, y, Y, spec, seed, cfg, cols) for Y in (years or S.SCOPES[scope])]
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    es = pd.concat([q["es"] for q in parts], ignore_index=True) if parts[0]["es"] is not None else None
    assert np.isfinite(fc["f"]).all() and (fc["f"] > 0).all()
    return fc, es, [q["meta"] for q in parts], list(cols)


def run_series(k: str, cfg: S.Cfg, seed: int, scope: str) -> None:
    """Ряд ступени k, зерно seed: регистрация обязана быть до расчёта; готовый ряд не перезаписывается; запись атомарна."""
    pq, js = S.files(k, scope, (seed,))[0], S.meta_path(k, scope, seed)
    esq = S.es_files(k, scope, (seed,))[0] if cfg.h == 1 else None
    keys.refuse_overwrite(*[p for p in (pq, esq, js) if p])
    S.registered(k, cfg, scope)
    fc, es, steps, cols = forecast(cfg, seed, scope)
    meta = {"cfg": k, "id": S.label(k) + (".full" if scope == "full" else ""), "h": cfg.h, "seed": seed, "scope": scope, "stage_cfg": cfg.__dict__, "spec": spec_of(cfg.h, scope),
            "lightgbm": lgb.__version__, "n_features": len(cols), "code_sha": S.code_sha(), "data_sha": keys.data_sha(), "steps": steps}
    for p, d in ((pq, fc), (esq, es)):
        if p is not None:
            d.to_parquet(Path(p).with_suffix(".tmp"))
            os.replace(Path(p).with_suffix(".tmp"), p)
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))
