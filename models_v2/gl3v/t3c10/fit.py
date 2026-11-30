"""T3, цикл C10: движок обучения шага. Первая модель (ES-фаза) — как у `T3c2.RG4` (`c2core.fit_one`); финальная — на всех закрытых парах с n = best_iteration (TR).

Шаг Y (P-деление `eng.make_split`, esy 1): первая модель — обучение t⁺ ≤ 31.12.(Y−2), блок ES — год Y−1 (t⁺ ≤ 31.12.(Y−1)), patience 50. Без дообучения (refit = False) прогноз
теста — первой моделью (≡ RG4 до K1p). С дообучением — модель на ВСЕХ парах t⁺ ≤ 31.12.(Y−1) (включая блок ES), деревьев ровно n* = best_iteration первой модели, без ES.
Прогноз ES-блока (`f_es`) — всегда первой моделью (вход K1p). Закрытые `t3.*` только импортируются. После регистрации файл не правится.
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

from models_v2.gl3v.t3 import c2core, core, eng, keys, s4
from models_v2.gl3v.t3c5 import fit as f5
from models_v2.gl3v.t3c6 import fit as f6
from models_v2.gl3v.t3c10 import spec as S

warnings.filterwarnings("ignore", message="X does not have valid feature names")


def spec_of(cfg: S.Cfg, scope: str = "dev") -> dict:
    """Спецификация `T3c2.RG4` (chain_h1.json). year: годовые HP S4a×RG4, на full шаги ≥ 2022 — медиана 2018–2021 (`hp_ext`); const: один набор — та же медиана — для всех шагов."""
    sp = json.loads(S.CHAIN.read_text())["spec"]
    if cfg.hp == "const":
        med = s4.med_hp([sp["hp_by_year"][str(Y)] for Y in range(2018, 2022)])
        med["n_estimators"] = int(round(med["n_estimators"]))
        sp["hp_by_year"] = {str(Y): dict(med) for Y in range(2017, 2027)}
        return sp
    return f5.hp_ext(sp) if scope == "full" else sp


def feat_idx(cols, n: int) -> list:
    return list(range(len(cols))) if n == 234 else f6.own_idx(list(cols))


def leaves(m) -> int:
    return int(sum(t["num_leaves"] for t in m.booster_.dump_model()["tree_info"]))


def fit_step(pr, X, y, Y: int, spec: dict, seed: int, refit: bool, h: int = S.H) -> dict:
    """Шаг Y: прогноз теста (год Y), прогноз ES-блока первой моделью, метаданные. Все утверждения — границы PIT и состав обучения (№ 99, № 100)."""
    fit, es, test, ref = eng.make_split(pr, Y, spec)
    cut = pd.Timestamp(Y - 1, 12, 31)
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
        assert pr.loc[ref, "tp"].max() <= cut, "финальная модель: пара с t⁺ > 31.12.(Y−1) («год Y» в обучении)"
        assert set(es) <= set(ref) and len(ref) == int((pr["tp"] <= cut).sum()), "финальная модель обязана включать все закрытые пары (№ 100)"
        mf = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y, max(1, bi))).fit(X[ref], y[ref])
        assert mf.booster_.num_trees() == max(1, bi), "число деревьев финальной модели ≠ best_iteration"
        meta |= {"n_ref": len(ref), "max_tp_ref": str(pr.loc[ref, "tp"].max().date())}
    keys2 = ["date", "ticker"]
    te = pr.loc[test, keys2].assign(rv=pr.loc[test, "y"].to_numpy(), f=eng._pred(mf, X, test))
    ed = pr.loc[es, keys2].assign(rv=pr.loc[es, "y"].to_numpy(), f_es=eng._pred(m, X, es), step=Y)
    return {"test": te, "es": ed, "meta": meta | {"n_trees": int(mf.booster_.num_trees()), "leaves": leaves(mf), "fit_sec": round(time.time() - t0, 3)}}


def forecast(cfg: S.Cfg, seed: int, scope: str, years=None, mat=None, perm=None) -> tuple:
    """(прогноз теста, прогноз ES, мета шагов, имена признаков). `mat` — результат `c2core.matrix2`; perm — блочная перестановка строк признаков (контроль к2)."""
    spec = spec_of(cfg, scope)
    pr, X, y, _, _, cols = mat or c2core.matrix2(S.H, spec["feat"], "ln", scope)
    idx = feat_idx(cols, cfg.feats)
    Xs = X[:, idx] if cfg.feats != 234 else X
    if perm:
        Xs = Xs[eng.perm_rows(pr, int(perm))]
    parts = [fit_step(pr, Xs, y, Y, spec, seed, cfg.refit) for Y in (years or S.SCOPES[scope])]
    fc, es = (pd.concat([q[k] for q in parts], ignore_index=True) for k in ("test", "es"))
    assert np.isfinite(fc["f"]).all() and (fc["f"] > 0).all()
    return fc, es, [q["meta"] for q in parts], [cols[i] for i in idx]


def run_series(k: str, cfg: S.Cfg, seed: int, scope: str) -> None:
    """Ряд ступени k, зерно seed: регистрация обязана быть до расчёта; готовый ряд не перезаписывается; запись атомарна."""
    pq, esq, js = S.files(k, scope, (seed,))[0], S.es_files(k, scope, (seed,))[0], S.meta_path(k, scope, seed)
    keys.refuse_overwrite(pq, esq, js)
    S.registered(k, cfg, scope)
    fc, es, steps, cols = forecast(cfg, seed, scope)
    meta = {"cfg": k, "id": f"{S.label(k)}" + (".full" if scope == "full" else ""), "h": S.H, "seed": seed, "scope": scope, "stage_cfg": cfg.__dict__, "spec": spec_of(cfg, scope),
            "lightgbm": lgb.__version__, "n_features": len(cols), "features": cols if cfg.feats != 234 else None, "code_sha": S.code_sha(), "data_sha": keys.data_sha(), "steps": steps}
    for p, d in ((pq, fc), (esq, es)):
        d.to_parquet(Path(p).with_suffix(".tmp"))
        os.replace(Path(p).with_suffix(".tmp"), p)
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))
