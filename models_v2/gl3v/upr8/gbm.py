"""UPR8: движки XGBoost и LightGBM для ступеней упрощения. Новые оси сверх `t2s5.calc` и `t3s4.fit`: отбор входов по важности (topk), число листьев дерева (leaves), число корзин гистограммы (bins).

Отбор входов — PIT: на якоре A сначала обучается модель со всеми входами группы на ТЕХ ЖЕ строках, что и итоговая (блок ES — год A−1 с t⁺ ≤ 31.12.(A−1), обучение t⁺ ≤ 31.12.(A−2) (№ 99, № 228);
без ES — все закрытые пары t⁺ ≤ 31.12.(A−1)); берутся topk входов с наибольшим total_gain (XGBoost) / gain (LightGBM), при равенстве — по порядку столбцов; итоговая модель обучается только на них.
Важность не видит ни одной пары с t⁺ ≥ 01.01.A: `sel_rows` — точка подмены для теста-мутанта «отбор по всей выборке». Без новых осей прогноз совпадает с рядами `t2s5` / `t3s4` побитно (тест вложения).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.t2 import steps
from models_v2.gl3v.t2s5 import calc as xc
from models_v2.gl3v.t3 import eng, keys
from models_v2.gl3v.t3s2 import spec as S2
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.t3s4 import fit as lf


@dataclass(frozen=True)
class XCfg:
    """Спецификация XGBoost: поля `t2s5.calc.Cfg` плюс topk (отбор входов), leaves (max_leaves, lossguide), bins (max_bin)."""
    h: int
    cols: str
    depth: int
    cap: int
    fixed: int | None
    refit: int
    hp: str
    seeds: tuple
    topk: int | None = None
    leaves: int | None = None
    bins: int | None = None


@dataclass(frozen=True)
class LCfg:
    """Спецификация LightGBM: поля `t3s4.fit.Cfg` плюс topk (отбор входов) и leaves (num_leaves)."""
    n: int | None
    train: str
    refit: int
    cols: str
    seeds: tuple
    topk: int | None = None
    leaves: int | None = None


def t2cfg(c: XCfg) -> xc.Cfg:
    return xc.Cfg(c.h, c.cols, c.depth, c.cap, c.fixed, c.refit, c.hp, c.seeds)


def lcfg(c: LCfg) -> lf.Cfg:
    return lf.Cfg(c.n, c.train, c.refit, c.cols, c.seeds)


def top_k(gain: np.ndarray, k: int) -> np.ndarray:
    """Индексы k входов с наибольшей важностью (порядок столбцов сохраняется); равенство — по номеру столбца."""
    order = np.lexsort((np.arange(len(gain)), -np.asarray(gain, dtype=float)))
    return np.sort(order[:k])


def xgb_gain(m, n: int, n_cols: int) -> np.ndarray:
    """total_gain первых n деревьев по столбцам матрицы (нет в разбиениях — 0)."""
    g = np.zeros(n_cols)
    for key, v in m.get_booster()[:int(n)].get_score(importance_type="total_gain").items():
        g[int(key[1:])] = v
    return g


def hp_of(c: XCfg) -> dict:
    hp = xc.hp_of(t2cfg(c))
    if c.leaves:
        hp.update(grow_policy="lossguide", max_leaves=int(c.leaves))
    if c.bins:
        hp["max_bin"] = int(c.bins)
    return hp


def stage_rows(ctx, valid, A: int, fixed) -> tuple:
    """(обучение, блок ES | None) якоря A; утверждения о t⁺ (№ 99, № 228)."""
    if fixed is None:
        tr, va = ctx.block(A - 1, valid)
        assert ctx.tp[tr].max() <= np.datetime64(f"{A - 2}-12-31") and ctx.tp[va].max() <= np.datetime64(f"{A - 1}-12-31"), "блок ES вне t⁺"
        assert not np.intersect1d(tr, va).size, "блок ES входит в обучение (№ 99)"
        return tr, va
    tr = ctx.full(A, valid)
    assert ctx.tp[tr].max() <= np.datetime64(f"{A - 1}-12-31"), "обучение с t⁺ после якоря (№ 228)"
    return tr, None


def sel_rows(ctx, valid, A: int, fixed) -> tuple:
    """Строки, на которых считается важность: те же, что у итоговой модели (подмена в тесте-мутанте — вся выборка)."""
    return stage_rows(ctx, valid, A, fixed)


def _fit(X, t, tr, va, hp, seed, c: XCfg) -> tuple:
    if c.fixed is None:
        m, n, _ = steps.fit_es(X, t, tr, va, hp, seed, c.cap)
        return m, n
    return steps.fit_n(X, t, tr, hp, seed, c.fixed), c.fixed


def fit_anchor(ctx, Xg, t, valid, c: XCfg, A: int, seed: int) -> tuple:
    """(модель, число деревьев, номера выбранных входов, сведения) якоря A."""
    hp, t0 = hp_of(c), time.perf_counter()
    cols = np.arange(Xg.shape[1])
    if c.topk is not None and c.topk < Xg.shape[1]:
        sr, sv = sel_rows(ctx, valid, A, c.fixed)
        assert ctx.tp[sr].max() <= np.datetime64(f"{A - 1}-12-31"), "важность видит пары с t⁺ после якоря (утечка)"
        m0, n0 = _fit(Xg, t, sr, sv, hp, seed, c)
        cols = top_k(xgb_gain(m0, n0, Xg.shape[1]), c.topk)
    tr, va = stage_rows(ctx, valid, A, c.fixed)
    m, n = _fit(Xg[:, cols], t, tr, va, hp, seed, c)
    return m, n, cols, {"anchor": A, "seed": seed, "trees": int(n), "leaves": xc.leaves(m, n), "fit_sec": round(time.perf_counter() - t0, 3), "n_inputs": int(len(cols)), "cols": [int(i) for i in cols]}


def xgb_series(ctx, c: XCfg, seed: int, years) -> tuple:
    """(таблица date, ticker, step, y, F0, F, trees, seed, rv_m0; сведения о моделях). Модель якоря строится один раз."""
    t, valid = ctx.target("abs")
    Xg, models, fr = ctx.X[:, xc.input_idx(ctx, t2cfg(c))], {}, []
    for Y in years:
        A = xc.anchor(Y, c.refit)
        if A not in models:
            models[A] = fit_anchor(ctx, Xg, t, valid, c, A, seed)
        m, n, cols, inf = models[A]
        te = ctx.test(Y, np.ones(ctx.n, dtype=bool))
        if "pred_sec_sber" not in inf:
            sb = te[ctx.ticker[te] == "SBER"]
            t0 = time.perf_counter()
            steps.predict(m, Xg[:, cols], sb, n)
            inf["pred_sec_sber"], inf["pred_year"] = round(time.perf_counter() - t0, 4), Y
        F0 = ctx.back("abs", steps.predict(m, Xg[:, cols], te, n), te)
        fr.append(pd.DataFrame({"date": ctx.date[te], "ticker": ctx.ticker[te], "step": Y, "y": ctx.y[te], "F0": F0, "F": F0, "trees": n, "seed": seed, "rv_m0": ctx.m0[te]}))
    return pd.concat(fr, ignore_index=True), [v[3] for v in models.values()]


# ---- LightGBM ------------------------------------------------------------------------------------------------------------------------------------------------------
def lgb_params(spec: dict, seed: int, A: int, n, c: LCfg) -> dict:
    p = lf.params(spec, seed, A, n)
    if c.leaves:
        p["num_leaves"] = int(c.leaves)
    return p


def lgb_fit_model(pr, X, y, A: int, spec: dict, seed: int, c: LCfg) -> tuple:
    """(модель, номера выбранных входов, число обучающих строк): обучение — `fit` (без блока ES и без ES, № 99, № 228); важность — по тем же строкам."""
    assert c.train == "fit" and c.n, "UPR8: LightGBM — режим fit с заданным числом деревьев"
    fit, es, _, _ = eng.make_split(pr, A, spec)
    assert pr.loc[fit, "tp"].max() <= pd.Timestamp(A - 1, 12, 31), "обучение с t⁺ после якоря (№ 228)"
    assert not np.intersect1d(fit, es).size, "блок ES не входит в обучение (№ 99)"
    cols = np.arange(X.shape[1])
    if c.topk is not None and c.topk < X.shape[1]:
        rows = lgb_sel_rows(pr, fit, es, A)
        assert pr.loc[rows, "tp"].max() <= pd.Timestamp(A - 1, 12, 31), "важность видит пары с t⁺ после якоря (утечка)"
        m0 = lgb.LGBMRegressor(**lgb_params(spec, seed, A, c.n, c)).fit(X[rows], y[rows])
        cols = top_k(m0.booster_.feature_importance(importance_type="gain"), c.topk)
    m = lgb.LGBMRegressor(**lgb_params(spec, seed, A, c.n, c)).fit(X[fit][:, cols], y[fit])
    assert m.booster_.num_trees() == c.n, "число деревьев не равно заданному"
    return m, cols, len(fit)


def lgb_sel_rows(pr, fit, es, A: int) -> np.ndarray:
    """Строки важности LightGBM: те же, что у итоговой модели (подмена в тесте-мутанте — вся выборка)."""
    return fit


def lgb_series(c: LCfg, seed: int, years, mat=None) -> tuple:
    spec, names, R = S2.spec_of(f3.STATE)
    assert R == c.refit and names is None
    pr, X, y, cols = mat or eng.matrix(lf.H, spec["feat"], "full")
    idx = lf.sel_idx(cols, c.cols)
    Xs, parts, meta, cur = X[:, idx], [], [], (None, None, None, None)
    for Y in years:
        A = f3.model_year(Y, R)
        if cur[0] != A:
            t0 = time.perf_counter()
            m, sc, n_fit = lgb_fit_model(pr, Xs, y, A, spec, seed, c)
            cur = (A, m, sc, {"model_year": A, "n_fit": n_fit, "n_trees": int(m.booster_.num_trees()), "leaves": f3.leaves(m), "fit_sec": round(time.perf_counter() - t0, 3),
                              "n_inputs": int(len(sc)), "cols": [int(i) for i in sc]})
        test = pr.index[pr["date"].dt.year == Y].to_numpy()
        if "pred_sec_sber" not in cur[3]:
            tk = pr.loc[test, "ticker"].to_numpy()
            sb = test[tk == ("SBER" if "SBER" in tk else tk[0])]
            t0 = time.perf_counter()
            eng._pred(cur[1], Xs[:, cur[2]], sb)
            cur[3]["pred_sec_sber"], cur[3]["pred_year"] = round(time.perf_counter() - t0, 4), Y
        parts.append(pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=eng._pred(cur[1], Xs[:, cur[2]], test)))
        meta.append({"year": Y, **cur[3], "n_test": len(test)})
    return pd.concat(parts, ignore_index=True), meta, [cols[i] for i in idx]


def refuse_overwrite(paths) -> None:
    ex = [str(p) for p in paths if Path(p).exists()]
    if ex:
        raise SystemExit(f"ряд уже записан, перезапись запрещена (новая спецификация — новый id): {ex}")


def compute(kind: str, c, paths: list, years, meta: dict) -> None:
    """Ряды по зёрнам `c.seeds` в `paths` (рядом — `.json` с мета); готовый ряд не перезаписывается; регистрацию проверяет вызывающий до вызова."""
    assert len(paths) == len(c.seeds)
    refuse_overwrite(list(paths) + [Path(p).with_suffix(".json") for p in paths])
    Path(paths[0]).parent.mkdir(parents=True, exist_ok=True)
    cx = xc.make_ctx(c.h) if kind == "xgb" else None
    mat = eng.matrix(lf.H, S2.spec_of(f3.STATE)[0]["feat"], "full") if kind == "lgb" else None
    for seed, p in zip(c.seeds, paths):
        if kind == "xgb":
            df, inf = xgb_series(cx, c, seed, years)
            assert np.isfinite(df["F"]).all() and (df["F"] > 0).all()
            info = {**meta, "cfg": asdict(c), "hp": hp_of(c), "seed": seed, "models": inf, "years": list(years), "n_jobs": xc.NJOBS, "features_all": [cx.cols[i] for i in xc.input_idx(cx, t2cfg(c))]}
        else:
            df, inf, names = lgb_series(c, seed, years, mat)
            assert np.isfinite(df["f"]).all() and (df["f"] > 0).all()
            info = {**meta, "cfg": asdict(c), "seed": seed, "models": inf, "years": list(years), "n_jobs": lf.NJOBS, "features_all": names, "lightgbm": lgb.__version__, "data_sha": keys.data_sha()}
        df.to_parquet(Path(p).with_suffix(".tmp"))
        os.replace(Path(p).with_suffix(".tmp"), p)
        Path(p).with_suffix(".json").write_text(json.dumps(info, indent=1, sort_keys=True, default=str))
