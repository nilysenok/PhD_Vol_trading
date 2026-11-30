"""T3, цикл C10H22: движок обучения шага LightGBM h22. NOES (refit = False) — как `t3c3.fit.fit_noes`; Y1 (refit = True) — то же, но на всех закрытых парах t⁺ ≤ 31.12.(Y−1).

Шаг Y (P-деление `eng.make_split`, esy 1): `fit` — пары t⁺ ≤ 31.12.(Y−2) (база), `ref` — пары t⁺ ≤ 31.12.(Y−1) (включает год Y−1, закрытый по t⁺: очистка по t⁺ — эмбарго 22 сессий).
Число деревьев n фиксировано (n_json, как у базы), `eval_set` и остановки нет: блок Y−1 не определяет n (№ 99). Закрытые `t3.*` только импортируются. После регистрации файл не правится.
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

from models_v2.gl3v.t3 import c2core, eng, keys
from models_v2.gl3v.t3c10h22 import spec as S

warnings.filterwarnings("ignore", message="X does not have valid feature names")


def leaves(m) -> int:
    return int(sum(t["num_leaves"] for t in m.booster_.dump_model()["tree_info"]))


def fit_step(pr, X, y, Y: int, spec: dict, seed: int, refit: bool, h: int = S.H) -> dict:
    """Шаг Y: прогноз теста (год Y) и метаданные. Утверждения — границы PIT и состав обучения (№ 100, № 228, «год Y»)."""
    fit, es, test, ref = eng.make_split(pr, Y, spec)
    cut, cut2 = pd.Timestamp(Y - 1, 12, 31), pd.Timestamp(Y - 2, 12, 31)
    (n,) = spec["ntrees"]
    assert (pr.loc[test, "date"].dt.year == Y).all() and not np.intersect1d(ref, test).size, "тест не год Y или пары года Y в обучении"
    assert pr.loc[fit, "tp"].max() <= cut2, "база: обучение с t⁺ после 31.12.(Y−2)"
    idx = ref if refit else fit
    if refit:
        assert pr.loc[idx, "tp"].max() <= cut, "Y1: пара с t⁺ > 31.12.(Y−1) («год Y» или эмбарго < 22 сессий) в обучении"
        assert set(fit) <= set(idx) and len(idx) == int((pr["tp"] <= cut).sum()), "Y1 обязана включать все закрытые пары t⁺ ≤ 31.12.(Y−1) (№ 100)"
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y, n)).fit(X[idx], y[idx])  # без eval_set и callbacks: остановки нет, n фиксировано
    assert 1 <= m.booster_.num_trees() <= n, "число деревьев вне [1, n_json]"
    te = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=eng._pred(m, X, test))
    meta = {"year": Y, "n_fit": len(idx), "n_test": len(test), "n_trees": int(m.booster_.num_trees()), "n_max": int(n), "leaves": leaves(m), "max_tp_fit": str(pr.loc[idx, "tp"].max().date()),
            "n_base_fit": len(fit), "warnings": sorted({str(x.message) for x in w}), "fit_sec": round(time.time() - t0, 3)}
    return {"test": te, "meta": meta}


def forecast(cfg: S.Cfg, seed: int, scope: str, years=None, mat=None, perm=None) -> tuple:
    """(прогноз теста, мета шагов, имена признаков). `mat` — результат `c2core.matrix2`; perm — блочная перестановка строк признаков (контроль к2)."""
    spec = S.spec_of()
    assert spec["ntrees"] == [cfg.n]
    pr, X, y, _, _, cols = mat or c2core.matrix2(S.H, spec["feat"], "ln", scope)
    if perm:
        X = X[eng.perm_rows(pr, int(perm))]
    parts = [fit_step(pr, X, y, Y, spec, seed, cfg.refit) for Y in (years or S.SCOPES[scope])]
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    assert np.isfinite(fc["f"]).all() and (fc["f"] > 0).all()
    return fc, [q["meta"] for q in parts], list(cols)


def run_series(cfg: S.Cfg, seed: int, scope: str) -> None:
    """Ряд Y1, зерно seed: регистрация обязана быть до расчёта; готовый ряд не перезаписывается; запись атомарна."""
    pq, js = S.files(scope, (seed,))[0], S.meta_path(scope, seed)
    keys.refuse_overwrite(pq, js)
    S.registered(cfg, scope)
    fc, steps, cols = forecast(cfg, seed, scope)
    meta = {"cfg": S.ID, "id": S.label() + (".full" if scope == "full" else ""), "h": S.H, "seed": seed, "scope": scope, "stage_cfg": cfg.__dict__, "spec": S.spec_of(), "lightgbm": lgb.__version__,
            "n_features": len(cols), "code_sha": S.code_sha(), "data_sha": keys.data_sha(), "steps": steps}
    Path(pq).parent.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(Path(pq).with_suffix(".tmp"))
    os.replace(Path(pq).with_suffix(".tmp"), pq)
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))
