"""T3S4: LightGBM h5 — дополнительное упрощение (`S4_CARD.md`): группы собственных признаков и число деревьев без ES. Движок обучения.

Состояние — `T3S2.R2` (общие HP шага 2022, переобучение раз в 2 года, модели шагов 2017, 2019, 2021, 2023, 2025, P-деление `t3.eng.make_split`). Модель якоря обучается через `t3s3.fit.fit_model`
(режимы `es` — как R2, блок ES не входит в обучение, № 99; `fit` — n деревьев без ES, обучение без бывшего блока ES; обучение строго по t⁺ ≤ 31.12.(A−1), № 228). Здесь добавлен только выбор признаков по группе.
`t3.eng`, `t3s2.*`, `t3s3.fit` только импортируются.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.t3 import eng, keys
from models_v2.gl3v.t3c6 import fit as f6
from models_v2.gl3v.t3s2 import spec as S2
from models_v2.gl3v.t3s3 import fit as f3

H, FIRST, NJOBS = f3.H, f3.FIRST, 2
STATE = f3.STATE
DROP = {"ALL": (), "F20": ("rv_annualized", "bv_annualized", "jump_annualized")}
DROP["F19"] = DROP["F20"] + ("bv",)
DROP["F17"] = DROP["F19"] + ("volume", "close")
DROP["F15"] = DROP["F17"] + ("rskew", "rkurt")
DROP["F12"] = DROP["F15"] + ("rv_morning", "rv_midday", "rv_evening")
SIZE = {"ALL": 23, "F20": 20, "F19": 19, "F17": 17, "F15": 15, "F12": 12}


@dataclass(frozen=True)
class Cfg:
    """Полная спецификация ряда: число деревьев (None — ES), состав обучения (es | fit), период переобучения (лет), группа признаков, зёрна."""
    n: int | None
    train: str
    refit: int
    cols: str
    seeds: tuple


def n_inputs(cfg: Cfg) -> int:
    return SIZE[cfg.cols]


def sel_idx(cols: list, group: str) -> list:
    """Индексы собственных признаков группы в матрице; `rv` не отбрасывается; размер обязан равняться объявленному."""
    idx = [i for i in f6.own_idx(cols) if cols[i] not in DROP[group]]
    assert len(idx) == SIZE[group], f"входов группы {group}: {len(idx)}, объявлено {SIZE[group]}"
    return idx


def params(spec: dict, seed: int, Y: int, n: int | None) -> dict:
    p = eng._params(spec, H, seed, Y, n)
    p["n_jobs"] = NJOBS
    return p


def fit_model(pr, X, y, A: int, spec: dict, seed: int, cfg: Cfg) -> tuple:
    """(модель, число обучающих строк, число деревьев) якоря A; как `t3s3.fit.fit_model`, но потоков NJOBS = 2; составы обучения проверяются утверждениями."""
    fit, es, _, _ = eng.make_split(pr, A, spec)
    if cfg.train == "es":
        assert not np.intersect1d(fit, es).size and pr.loc[fit, "tp"].max() < pr.loc[es, "date"].min(), "блок ES в обучении или обучение закрыто после начала блока (№ 99)"
        m = lgb.LGBMRegressor(**params(spec, seed, A, None)).fit(X[fit], y[fit], eval_set=[(X[es], y[es])], callbacks=[lgb.early_stopping(eng.PATIENCE, verbose=False)])
        return m, len(fit), int(m.booster_.num_trees())
    assert pr.loc[fit, "tp"].max() <= pd.Timestamp(A - 1, 12, 31), "обучение с t⁺ после якоря (№ 228)"
    assert not np.intersect1d(fit, es).size, "блок ES не входит в обучение (№ 99)"
    m = lgb.LGBMRegressor(**params(spec, seed, A, cfg.n)).fit(X[fit], y[fit])
    assert m.booster_.num_trees() == cfg.n, "число деревьев не равно заданному"
    return m, len(fit), int(m.booster_.num_trees())


def forecast(cfg: Cfg, seed: int, years, mat=None) -> tuple:
    """(прогноз по годам `years`, мета моделей, имена признаков). Модель якоря обучается один раз и прогнозирует все свои годы из `years`."""
    spec, names, R = S2.spec_of(STATE)
    assert R == cfg.refit and names is None and cfg.train in ("es", "fit")
    pr, X, y, cols = mat or eng.matrix(H, spec["feat"], "full")
    idx = sel_idx(cols, cfg.cols)
    Xs, parts, meta, cur = X[:, idx], [], [], (None, None, None)
    for Y in years:
        A = f3.model_year(Y, R)
        if cur[0] != A:
            t0 = time.perf_counter()
            m, n_fit, n_trees = fit_model(pr, Xs, y, A, spec, seed, cfg)
            cur = (A, m, {"model_year": A, "n_fit": n_fit, "n_trees": n_trees, "leaves": f3.leaves(m), "fit_sec": round(time.perf_counter() - t0, 3)})
        test = pr.index[pr["date"].dt.year == Y].to_numpy()
        if "pred_sec_sber" not in cur[2]:
            tk = pr.loc[test, "ticker"].to_numpy()
            sb = test[tk == ("SBER" if "SBER" in tk else tk[0])]
            t0 = time.perf_counter()
            eng._pred(cur[1], Xs, sb)
            cur[2]["pred_sec_sber"], cur[2]["pred_year"] = round(time.perf_counter() - t0, 4), Y
        parts.append(pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=eng._pred(cur[1], Xs, test)))
        meta.append({"year": Y, **cur[2], "n_test": len(test)})
    return pd.concat(parts, ignore_index=True), meta, [cols[i] for i in idx]


def refuse_overwrite(paths) -> None:
    ex = [str(p) for p in paths if Path(p).exists()]
    if ex:
        raise SystemExit(f"ряд уже записан, перезапись запрещена (новая спецификация — новый id): {ex}")


def compute(cfg: Cfg, paths: list, years, meta: dict) -> None:
    """Ряды по зёрнам `cfg.seeds` в `paths` (рядом — `.json`). Готовый ряд не перезаписывается; регистрацию проверяет вызывающий до вызова."""
    assert len(paths) == len(cfg.seeds)
    refuse_overwrite(list(paths) + [Path(p).with_suffix(".json") for p in paths])
    Path(paths[0]).parent.mkdir(parents=True, exist_ok=True)
    mat = eng.matrix(H, S2.spec_of(STATE)[0]["feat"], "full")
    for seed, p in zip(cfg.seeds, paths):
        fc, steps, cols = forecast(cfg, seed, years, mat)
        assert np.isfinite(fc["f"]).all() and (fc["f"] > 0).all()
        info = {**meta, "cfg": cfg.__dict__, "seed": seed, "features": cols, "lightgbm": lgb.__version__, "data_sha": keys.data_sha(), "years": list(years), "models": steps, "n_jobs": NJOBS}
        fc.to_parquet(Path(p).with_suffix(".tmp"))
        os.replace(Path(p).with_suffix(".tmp"), p)
        Path(p).with_suffix(".json").write_text(json.dumps(info, indent=1, sort_keys=True, default=str))
