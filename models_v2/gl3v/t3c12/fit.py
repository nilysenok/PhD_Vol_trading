"""T3, цикл C12: движок обучения шага. Один код для h22 (NOES: n фиксировано, без остановки) и h1 (RG4: ES по блоку Y−1, K1p вне), с набором признаков `Cfg.feats`.

Набор признаков — подмножество столбцов матрицы основы (`c2core.matrix2`): all — все 234 (код равен `T3c3.NOES` и `T3c2.RG4` до K1p побитно), own — 23 собственных,
own+ID / own+GL / own+MA — плюс группа внешних. Всё остальное (деление P, n, HP, ES, зёрна, цель ln RV) — как у основы. Закрытые `t3.*` только импортируются.
После регистрации файл не правится.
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
from models_v2.gl3v.t3c12 import spec as S

warnings.filterwarnings("ignore", message="X does not have valid feature names")


def spec_of(h: int, scope: str = "dev") -> dict:
    """h22: спецификация NOES (одна для dev и full); h1: RG4 (`chain_h1.json`), на full шаги ≥ 2022 — медиана выборов 2018–2021 (`hp_ext`, как у `T3c5.RG4f`)."""
    if h == 22:
        sp = f3.noes_spec()
        assert sp["ntrees"] == [core.load_params(22)["n_estimators"]]
        return sp
    sp = json.loads(S.CHAIN1.read_text())["spec"]
    return f5.hp_ext(sp) if scope == "full" else sp


def select(pr: pd.DataFrame, X: np.ndarray, cols: list, idx: list, aligned: bool = True) -> np.ndarray:
    """Матрица набора признаков: столбцы `idx` матрицы X. aligned — каждый столбец равен одноимённому столбцу пар на тех же строках (признак строки d — признак дня d, не d+1)."""
    Xs = X[:, idx]
    if aligned:
        ref = pr[[cols[i] for i in idx]].to_numpy(float)
        clean = lambda a: np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)  # noqa: E731
        assert np.array_equal(clean(Xs), clean(ref)), "признаки строки не совпали со столбцами пар того же дня (сдвиг по датам)"
    return Xs


def leaves(m) -> int:
    return int(sum(t["num_leaves"] for t in m.booster_.dump_model()["tree_info"]))


def fit_step(pr, X, y, Y: int, spec: dict, seed: int, cfg: S.Cfg, cols: list, aligned: bool = True) -> dict:
    """Шаг Y: прогноз теста, прогноз ES-блока (h1), метаданные. Утверждения — границы PIT и состав обучения (№ 99, № 228, «год Y»)."""
    h = cfg.h
    idx = S.columns(cols, cfg.feats)
    Xs = select(pr, X, cols, idx, aligned)
    fit, es, test, ref = eng.make_split(pr, Y, spec)
    cut, cut2 = pd.Timestamp(Y - 1, 12, 31), pd.Timestamp(Y - 2, 12, 31)
    use_es = spec["ntrees"] is None
    assert (pr.loc[test, "date"].dt.year == Y).all() and not np.intersect1d(ref, test).size, "тест не год Y или пары года Y в обучении"
    assert pr.loc[fit, "tp"].max() <= cut2, "обучение с t⁺ после 31.12.(Y−2) (эмбарго h, № 228)"
    assert not np.intersect1d(fit, es).size, "блок ES в обучении (№ 99)"
    assert pr.loc[es, "tp"].max() <= cut, "блок ES не закрыт к 31.12.(Y−1)"
    t0 = time.time()
    n = None if use_es else int(spec["ntrees"][0])
    kw = {"eval_set": [(Xs[es], y[es])], "callbacks": [lgb.early_stopping(core.PATIENCE, verbose=False)]} if use_es else {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y, n)).fit(Xs[fit], y[fit], **kw)
    if not use_es:
        assert 1 <= m.booster_.num_trees() <= n, "число деревьев вне [1, n_json]"
    k2 = ["date", "ticker"]
    te = pr.loc[test, k2].assign(rv=pr.loc[test, "y"].to_numpy(), f=eng._pred(m, Xs, test))
    ed = pr.loc[es, k2].assign(rv=pr.loc[es, "y"].to_numpy(), f_es=eng._pred(m, Xs, es), step=Y) if use_es else None
    meta = {"year": Y, "n_fit": len(fit), "n_es": len(es) if use_es else 0, "n_test": len(test), "best_iteration": int(m.best_iteration_ or 0), "n_trees": int(m.booster_.num_trees()),
            "n_features": len(idx), "leaves": leaves(m), "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "warnings": sorted({str(x.message) for x in w}),
            "fit_sec": round(time.time() - t0, 3)}
    return {"test": te, "es": ed, "meta": meta}


def forecast(cfg: S.Cfg, seed: int, scope: str, years=None, mat=None, perm=None) -> tuple:
    """(прогноз теста, прогноз ES или None, мета шагов, имена признаков набора). `mat` — результат `c2core.matrix2`; perm — блочная перестановка строк признаков (контроль к2)."""
    spec = spec_of(cfg.h, scope)
    pr, X, y, _, _, cols = mat or c2core.matrix2(cfg.h, spec["feat"], "ln", scope)
    if perm:
        X = X[eng.perm_rows(pr, int(perm))]
    parts = [fit_step(pr, X, y, Y, spec, seed, cfg, cols, aligned=not perm) for Y in (years or S.SCOPES[scope])]
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    es = pd.concat([q["es"] for q in parts], ignore_index=True) if parts[0]["es"] is not None else None
    assert np.isfinite(fc["f"]).all() and (fc["f"] > 0).all()
    return fc, es, [q["meta"] for q in parts], [cols[i] for i in S.columns(cols, cfg.feats)]


def run_series(k: str, cfg: S.Cfg, seed: int, scope: str) -> None:
    """Ряд ступени k, зерно seed: регистрация обязана быть до расчёта; готовый ряд не перезаписывается; запись атомарна."""
    assert S.own_series(k), f"{k}: собственного ряда нет (калибровка готового ряда основы)"
    pq, js = S.files(k, scope, (seed,))[0], S.meta_path(k, scope, seed)
    esq = S.es_files(k, scope, (seed,))[0] if cfg.h == 1 else None
    keys.refuse_overwrite(*[p for p in (pq, esq, js) if p])
    S.registered(k, cfg, scope)
    fc, es, steps, cols = forecast(cfg, seed, scope)
    meta = {"cfg": k, "id": S.label(k) + (".full" if scope == "full" else ""), "h": cfg.h, "seed": seed, "scope": scope, "stage_cfg": cfg.__dict__, "spec": spec_of(cfg.h, scope),
            "lightgbm": lgb.__version__, "n_features": len(cols), "features": cols, "code_sha": S.code_sha(), "data_sha": keys.data_sha(), "steps": steps}
    for p, d in ((pq, fc), (esq, es)):
        if p is not None:
            d.to_parquet(Path(p).with_suffix(".tmp"))
            os.replace(Path(p).with_suffix(".tmp"), p)
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))
