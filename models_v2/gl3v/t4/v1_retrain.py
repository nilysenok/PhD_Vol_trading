"""Перезапуск шага Y исходных моделей V1 (HAR-J, XGBoost, LightGBM) для валидационных прогнозов года Y-1.

Повторяет `walk_forward_full.py:136-249` (режим годового шага `diss` общего модуля: обучение год < Y-1,
ранняя остановка и валидация — год Y-1): те же признаки (панель `diss` с заполнением медианой побитно равна
data/prepared), гиперпараметры `moex_volatility/models/*/params_h*.json`, random_state 42, ранняя остановка 50.
Отличие: n_jobs = 1 (квота процесса; в оригинале −1). Выход: part ∈ {val, test}, model, date, ticker, rv_actual, rv_pred, tp.

CLI: python3 -m models_v2.gl3v.t4.v1_retrain Y h
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/regen/gl3v/T4"
PARAMS = ROOT / "moex_volatility/models"
SEED = 42
ES_ROUNDS = 50


def params(model: str, h: int) -> dict:
    p = json.loads((PARAMS / model / f"params_h{h}.json").read_text())
    if model == "xgboost":
        p = {k: v for k, v in p.items() if k != "early_stopping_rounds"}
        p.update({"tree_method": "hist", "verbosity": 0, "random_state": SEED, "n_jobs": 1,
                  "early_stopping_rounds": ES_ROUNDS})
    else:
        p.update({"verbosity": -1, "random_state": SEED, "n_jobs": 1})
    return p


def harj_columns(panel: pd.DataFrame) -> list:
    har = json.loads(data.CONFIG.read_text())["har_features"]
    jump = [c for c in panel.columns if "jump" in c.lower() and "target" not in c.lower() and "idx_" not in c.lower()]
    return har + [c for c in jump if c not in har]


def _clean(x):
    return np.nan_to_num(x, nan=0, posinf=0, neginf=0)


def fit_step(panel: pd.DataFrame, year: int, h: int) -> pd.DataFrame:
    """Три модели шага `year`, горизонт h; прогнозы на валидации (год-1) и тесте (год)."""
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.linear_model import LinearRegression

    pr = data.pairs(panel, h)
    st = wf.split(pr, year, mode="diss")
    fc, hc = data.feature_cols(), harj_columns(panel)
    tr, va, te = pr.loc[st.train], pr.loc[st.val], pr.loc[st.test]
    ytr, yva = np.log(tr["y"].values + 1e-10), np.log(va["y"].values + 1e-10)
    X = {k: _clean(d[fc].values) for k, d in (("tr", tr), ("va", va), ("te", te))}
    H = {k: _clean(np.log(d[hc].values.clip(1e-10))) for k, d in (("tr", tr), ("va", va), ("te", te))}
    preds = {}
    m = LinearRegression().fit(H["tr"], ytr)
    preds["har"] = {k: np.clip(np.exp(m.predict(H[k])), 1e-10, None) for k in ("va", "te")}
    m = xgb.XGBRegressor(**params("xgboost", h)).fit(X["tr"], ytr, eval_set=[(X["va"], yva)], verbose=False)
    preds["xgboost"] = {k: np.clip(np.exp(m.predict(X[k])), 1e-10, None) for k in ("va", "te")}
    m = lgb.LGBMRegressor(**params("lightgbm", h)).fit(
        X["tr"], ytr, eval_set=[(X["va"], yva)], callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
    preds["lightgbm"] = {k: np.clip(np.exp(m.predict(X[k])), 1e-10, None) for k in ("va", "te")}
    parts = []
    for name, d, k in (("val", va, "va"), ("test", te, "te")):
        for model in preds:
            parts.append(pd.DataFrame({"part": name, "model": model, "date": d["date"].values,
                                       "ticker": d["ticker"].values, "rv_actual": d["y"].values,
                                       "rv_pred": preds[model][k], "tp": d["tp"].values}))
    return pd.concat(parts, ignore_index=True)


def path(year: int, h: int) -> Path:
    return OUT / f"V1_retrain_h{h}_y{year}.parquet"


if __name__ == "__main__":
    y, h = int(sys.argv[1]), int(sys.argv[2])
    if not 2017 <= y <= 2021:
        raise SystemExit("только шаги dev 2017–2021")
    t0 = time.time()
    panel = data.load("dev", fill="median")
    OUT.mkdir(parents=True, exist_ok=True)
    df = fit_step(panel, y, h)
    df.to_parquet(path(y, h))
    print(f"шаг {y} h={h}: {len(df)} строк, {time.time() - t0:.0f} с -> {path(y, h).name}")
