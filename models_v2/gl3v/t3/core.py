"""T3, цикл 1: ядро обучения LightGBM по D-делению (S0, S1a); только scope dev, только общий модуль L0.

D-деление (карточка, разд. 3) = режим `diss` общего `wf.split`: fit — год t < Y−1, ES-блок — год Y−1, тест — год Y.
Заполнение пропусков — медианой (режим diss, как в обучающих данных диссертации), затем inf → 0 (`clean_features`).
Признаки — только 234 диссертации (data.feature_names); HAR-J ни признаком, ни базой.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf

ROOT = Path(__file__).resolve().parents[3]
PARAMS_DIR = ROOT / "moex_volatility/models/lightgbm"
OUT = ROOT / "data/regen/gl3v/T3"
EPS = 1e-10
PATIENCE = 50
HAR_MARKERS = ("har", "hj", "v9")


def sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_params(p: dict) -> str:
    return hashlib.sha256(json.dumps(p, sort_keys=True, default=str).encode()).hexdigest()


def load_params(h: int) -> dict:
    return json.loads((PARAMS_DIR / f"params_h{h}.json").read_text())


def make_params(h: int, boosting: str, seed: int) -> dict:
    """Параметры json диссертации; boosting и seed заданы явно; 1 поток, детерминизм (карточка, разд. 0)."""
    p = load_params(h)
    p.update(boosting_type=boosting, random_state=seed, n_jobs=1, deterministic=True, force_row_wise=True)
    return p


def config_problems(p: dict) -> list:
    """MT3-05: согласованность конфигурации (мёртвый бэггинг при subsample < 1 и subsample_freq = 0)."""
    bad = []
    if float(p.get("subsample", 1.0)) < 1.0 and int(p.get("subsample_freq", 0)) == 0:
        bad.append("мёртвый параметр: subsample < 1 при subsample_freq = 0")
    return bad


def assert_no_harj(cols) -> None:
    """MT3-18: ни одного имени HAR-J среди признаков (регистр не важен)."""
    hit = [c for c in cols if any(m in c.lower() for m in HAR_MARKERS)]
    if hit:
        raise ValueError(f"имена HAR-J среди признаков: {hit}")


def prepare(h: int):
    """Пары шкалы О dev, матрица признаков (медиана → inf→0), цель ln(y + eps). Возвращает (pr, X, ylog, cols)."""
    panel = data.load("dev", "diss", fill="median")
    pr = data.pairs(panel, h, "O").reset_index(drop=True)
    cols = data.feature_names("diss")
    assert_no_harj(cols)
    X = np.nan_to_num(pr[cols].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    assert (pr["tp"].max() <= pd.Timestamp("2021-12-31")) and (pr["date"].max() <= pd.Timestamp("2021-12-31"))
    return pr, X, np.log(pr["y"].to_numpy(float) + EPS), cols


def fit_step(pr, X, y, st, boosting: str, h: int, seed: int) -> dict:
    """Одно обучение шага: fit по st.train, ES по st.val (callback early_stopping(50) как в коде диссертации)."""
    p = make_params(h, boosting, seed)
    assert not set(st.train) & set(st.val), "MT3-01: ES-блок пересекается с fit"
    assert pr.loc[st.train, "date"].max() < pd.Timestamp(st.year - 1, 1, 1)
    t0, c0 = time.time(), time.process_time()
    m = lgb.LGBMRegressor(**p)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.fit(X[st.train], y[st.train], eval_set=[(X[st.val], y[st.val])],
              callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    warn = sorted({str(x.message) for x in w})
    f = lambda idx: np.clip(np.exp(m.predict(X[idx])), EPS, None)
    cols = ["date", "ticker"]
    te = pr.loc[st.test, cols].assign(rv=pr.loc[st.test, "y"].to_numpy(), f=f(st.test))
    es = pr.loc[st.val, cols].assign(rv=pr.loc[st.val, "y"].to_numpy(), f_es=f(st.val), step=st.year)
    meta = {"year": st.year, "n_fit": len(st.train), "n_es": len(st.val), "n_test": len(st.test),
            "n_trees": int(m.booster_.num_trees()), "best_iteration": int(m.best_iteration_ or 0),
            "n_estimators": int(p["n_estimators"]), "warnings": warn, "wall_s": time.time() - t0,
            "cpu_s": time.process_time() - c0, "config_problems": config_problems(p)}
    return {"test": te, "es": es, "meta": meta}


def run_config(cfg: str, h: int, boosting: str, seed: int, years=wf.STEPS["dev"], save: bool = True) -> dict:
    """Все шаги dev одной конфигурации (D-деление); при save — parquet прогнозов, ES-прогнозов и JSON метаданных."""
    pr, X, y, cols = prepare(h)
    parts = [fit_step(pr, X, y, wf.split(pr, Y, mode="diss"), boosting, h, seed) for Y in years]
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    es = pd.concat([q["es"] for q in parts], ignore_index=True)
    meta = {"cfg": cfg, "h": h, "seed": seed, "boosting": boosting, "lightgbm": lgb.__version__,
            "params_sha": sha_params(make_params(h, boosting, seed)), "code_sha": sha_file(Path(__file__)),
            "steps": [q["meta"] for q in parts], "cpu_s_total": sum(q["meta"]["cpu_s"] for q in parts)}
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        fc.to_parquet(OUT / f"{cfg}.h{h}.s{seed}.parquet")
        es.to_parquet(OUT / f"{cfg}.h{h}.es.s{seed}.parquet")
        (OUT / f"{cfg}.h{h}.s{seed}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return {"fc": fc, "es": es, "meta": meta}
