"""T3S3: LightGBM h5 — деревья без ранней остановки и одно зерно (`docs/otchety/gl3v/RAZBOR_9/LIST_L5.md`). Движок обучения.

Основа — состояние `T3S2.R2` (23 собственных признака, общие HP шага 2022, переобучение раз в 2 года: модели шагов 2017, 2019, 2021, 2023, 2025), P-деление `t3.eng.make_split`.
Режимы обучения модели шага A (`Cfg.train`): `es` — как R2: ES patience 50 по блоку Y−2…Y−1, обучение t⁺ ≤ 31.12.(A−3); `all` — G250: без ES и без блока валидации, ровно `n` деревьев,
обучение на всех закрытых парах t⁺ ≤ 31.12.(A−1), включая бывший блок ES; `fit` — абляция: `n` деревьев без ES, но обучение без бывшего блока ES (как у R2).
Блок ES в обучение режима `es` не входит (№ 99); `t3.eng`, `t3s2.*` только импортируются.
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

H, FIRST, NJOBS = 5, 2017, 4  # потоки LightGBM по распоряжению дирижёра (в карточке 1); при `deterministic` результат проверяется побитно тестом вложения
STATE = S2.state_dict({"hp": "common", "retr": 2})  # состояние R2 (T3S2)


@dataclass(frozen=True)
class Cfg:
    """Полная спецификация ряда: число деревьев (None — ES), состав обучения (es | all | fit), период переобучения (лет), зёрна."""
    n: int | None
    train: str
    refit: int
    seeds: tuple


def model_year(Y: int, R: int) -> int:
    return FIRST + R * ((Y - FIRST) // R)


def params(spec: dict, seed: int, Y: int, n: int | None) -> dict:
    p = eng._params(spec, H, seed, Y, n)
    p["n_jobs"] = NJOBS
    return p


def leaves(m) -> int:
    """Число листьев всех деревьев модели — число оцениваемых параметров (43)."""
    return int(sum(t["num_leaves"] for t in m.booster_.dump_model()["tree_info"]))


def fit_model(pr, X, y, A: int, spec: dict, seed: int, cfg: Cfg) -> tuple:
    """(модель, число обучающих строк, число деревьев) якоря A; составы обучения проверяются утверждениями."""
    fit, es, _, ref = eng.make_split(pr, A, spec)
    if cfg.train == "es":
        assert not np.intersect1d(fit, es).size and pr.loc[fit, "tp"].max() < pr.loc[es, "date"].min(), "блок ES в обучении или обучение закрыто после начала блока (№ 99)"
        m = lgb.LGBMRegressor(**params(spec, seed, A, None)).fit(X[fit], y[fit], eval_set=[(X[es], y[es])], callbacks=[lgb.early_stopping(eng.PATIENCE, verbose=False)])
        return m, len(fit), int(m.booster_.num_trees())
    tr = ref if cfg.train == "all" else fit
    assert pr.loc[tr, "tp"].max() <= pd.Timestamp(A - 1, 12, 31), "обучение с t⁺ после якоря"
    if cfg.train == "all":
        assert set(es) <= set(tr) and len(tr) == int((pr["tp"] <= pd.Timestamp(A - 1, 12, 31)).sum()), "G250: бывший блок ES и все закрытые пары обязаны входить в обучение"
    else:
        assert not np.intersect1d(tr, es).size, "абляция: блок ES не входит в обучение"
    m = lgb.LGBMRegressor(**params(spec, seed, A, cfg.n)).fit(X[tr], y[tr])
    assert m.booster_.num_trees() == cfg.n, "число деревьев не равно заданному"
    return m, len(tr), int(m.booster_.num_trees())


def forecast(cfg: Cfg, seed: int, years, mat=None) -> tuple:
    """(прогноз по годам `years`, мета моделей, имена признаков). Модель якоря обучается один раз и прогнозирует все свои годы из `years`."""
    spec, names, R = S2.spec_of(STATE)
    assert R == cfg.refit and names is None
    pr, X, y, cols = mat or eng.matrix(H, spec["feat"], "full")
    idx = f6.own_idx(cols)
    Xs, parts, meta, cur = X[:, idx], [], [], (None, None, None)
    for Y in years:
        A = model_year(Y, R)
        if cur[0] != A:
            t0 = time.perf_counter()
            m, n_fit, n_trees = fit_model(pr, Xs, y, A, spec, seed, cfg)
            cur = (A, m, {"model_year": A, "n_fit": n_fit, "n_trees": n_trees, "leaves": leaves(m), "fit_sec": round(time.perf_counter() - t0, 3)})
        test = pr.index[pr["date"].dt.year == Y].to_numpy()
        if "pred_sec_sber" not in cur[2]:
            tk = pr.loc[test, "ticker"].to_numpy()
            sb = test[tk == ("SBER" if "SBER" in tk else tk[0])]  # время прогноза одной бумаги; SBER, если есть в панели (синтетика тестов — первая бумага)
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
