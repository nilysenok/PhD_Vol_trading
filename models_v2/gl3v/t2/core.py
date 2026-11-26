"""T2 core: данные ступени X0 (режим diss), обучение XGBoost одним потоком, годовой QLIKE.

X0 (карточка T2, 3.1): json-HP, 234 признака диссертации с заполнением медианой train <= 2017 (L0 fill='median'),
цель ln(RV_{t+h}+1e-10), обучение год t < Y-1, ES patience 50 на годе Y-1, без очистки по t⁺ (wf mode='diss').
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from models_v2.gl3v.common import data, evalq, wf

ROOT = Path(__file__).resolve().parents[3]
PARAMS_JSON = ROOT / "moex_volatility/models/xgboost/params_h{h}.json"
DEV_END = pd.Timestamp("2021-12-31")
YEARS = tuple(range(2017, 2022))
PUBLISHED = {  # карточка 1.2, XGBoost диссертации, годовой пул QLIKE
    1: (0.2618, 0.3419, 0.2766, 0.3502, 0.2418),
    5: (0.3329, 0.4321, 0.3952, 0.8973, 0.3979),
    22: (0.3478, 0.4535, 0.4689, 1.0057, 0.5603),
}


def json_params(h: int, seed: int = 42, cap: int | None = None) -> dict:
    """HP json диссертации; потоки = 1 (nthread), seed явный; cap — потолок деревьев вместо n_estimators."""
    p = json.loads(Path(str(PARAMS_JSON).format(h=h)).read_text())
    p.update({"tree_method": "hist", "verbosity": 0, "random_state": seed, "n_jobs": 1, "max_bin": 256})
    if cap is not None:
        p["n_estimators"] = cap
    return p


def code_sha() -> str:
    """sha256 всех .py пакета t2 (имя + содержимое, в порядке имён) — для реестра."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def params_sha(obj) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def clean(X: np.ndarray) -> np.ndarray:
    """NaN и inf -> 0 (`clean_features` диссертации); применяется только к X0."""
    return np.nan_to_num(np.asarray(X, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


PREPARED = ROOT / "moex_volatility/data/prepared"
ORDER = ROOT / "data/regen/gl3v/T2/x0_order.parquet"


def x0_order() -> pd.DataFrame:
    """Порядок строк `all_data` оригинала (walk_forward_full.py:88): concat train, val, test, walkforward_2020… и
    `sort_values('date')` (quicksort, не устойчивая). Порядок строк влияет на subsample XGBoost, поэтому без него ворота X0
    не сходятся (0,614 вместо 0,560 в 2021). Читаются ТОЛЬКО ключи (date, ticker); значения 2022+ не читаются;
    в кэш пишутся ключи с датой <= 2021-12-31 и их ранг в полном порядке."""
    if ORDER.exists():
        return pd.read_parquet(ORDER)
    parts = [pd.read_parquet(PREPARED / f"{f}.parquet", columns=["date", "ticker"]) for f in ("train", "val", "test")]
    for y in range(2020, 2027):
        fp = PREPARED / f"walkforward_{y}.parquet"
        if fp.exists():
            d = pd.read_parquet(fp, columns=["date", "ticker"])
            if len(d) > 100:  # как оригинал: «if len(df) > 100»
                parts.append(d)
    k = pd.concat(parts).sort_values("date").reset_index(drop=True)
    k["date"] = pd.to_datetime(k["date"])
    k["rank"] = np.arange(len(k))
    k = k[k["date"] <= DEV_END].reset_index(drop=True)
    ORDER.parent.mkdir(parents=True, exist_ok=True)
    k.to_parquet(ORDER)
    return k


def load_x0(h: int) -> pd.DataFrame:
    """Пары h шкалы О с медианным заполнением в порядке строк оригинала. Читает scope 'full' только ради целей
    последних h строк 2021 и последних h строк года Y-1 (как оригинал); строки с датой > 2021-12-31 отбрасываются."""
    pr = data.pairs(data.load("full", "diss", fill="median"), h)
    pr = pr[pr["date"] <= DEV_END]
    pr = pr.merge(x0_order(), on=["date", "ticker"], how="left", validate="one_to_one")
    assert pr["rank"].notna().all()
    pr = pr.sort_values("rank").reset_index(drop=True)
    assert pr["date"].max() <= DEV_END
    return pr


def fit(params: dict, X, y, Xv, yv) -> xgb.XGBRegressor:
    """XGBRegressor с ранней остановкой (patience 50, rmse на ln) по (Xv, yv)."""
    m = xgb.XGBRegressor(**{**params, "early_stopping_rounds": 50})
    m.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
    return m


def predict(m: xgb.XGBRegressor, X) -> np.ndarray:
    """Прогноз по деревьям 0..best_iteration (включительно); без этого хвост patience попадает в прогноз (M-6)."""
    return np.exp(m.predict(X, iteration_range=(0, int(m.best_iteration) + 1)))


def year_qlike(rv: np.ndarray, f: np.ndarray) -> float:
    """Годовой пул QLIKE; строки rv <= 0 исключены (протокол разд. 2)."""
    ok = rv > 0
    return float(evalq.qlike(rv[ok], f[ok]).mean())


def run_x0_year(pr: pd.DataFrame, cols: list, h: int, year: int, seed: int = 42):
    """Один шаг X0: возвращает (model, test-кадр с F, секунды обучения)."""
    st = wf.split(pr, year, mode="diss")
    X = clean(pr.loc[st.train, cols].to_numpy())
    Xv = clean(pr.loc[st.val, cols].to_numpy())
    y = np.log(pr.loc[st.train, "y"].to_numpy() + 1e-10)
    yv = np.log(pr.loc[st.val, "y"].to_numpy() + 1e-10)
    t0 = time.time()
    m = fit(json_params(h, seed), X, y, Xv, yv)
    sec = time.time() - t0
    te = pr.loc[st.test, ["date", "ticker", "y"]].copy()
    te["F"] = np.clip(predict(m, clean(pr.loc[st.test, cols].to_numpy())), 1e-10, None)
    return m, te, sec
