"""VERIFY_B6: независимое переобучение XGBoost h22 Kc и h1 S1 (своя схема окон и проверки PIT).

Использованы только движки: `t2.ctx.Ctx` (матрица и порядок строк: от порядка зависит subsample XGBoost, воспроизвести его иначе нельзя)
и json гиперпараметров диссертации. Модули t2s3/t2s4/t3s3 не импортируются. Окна обучения, ES, якоря, PIT-утверждения — свои.

Запуск: PYTHONPATH=<корень> python3 b6_xgb.py <h22kc|h1s1> <n_jobs> <выходной.parquet>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from models_v2.gl3v.t2 import ctx as C  # noqa: E402  (движок: матрица пар)

DROP = ("n_estimators", "early_stopping_rounds", "n_jobs", "random_state", "verbosity", "tree_method", "max_bin")
E = lambda y: np.datetime64(f"{y}-12-31")  # noqa: E731


def hp(h: int, depth: int) -> dict:
    p = json.loads((ROOT / f"moex_volatility/models/xgboost/params_h{h}.json").read_text())
    return {**{k: v for k, v in p.items() if k not in DROP}, "max_depth": depth}


def model(par, seed, n, nj, es):
    kw = dict(tree_method="hist", max_bin=256, n_jobs=nj, verbosity=0, random_state=seed, n_estimators=n, **par)
    if es:
        kw["early_stopping_rounds"] = 50
    return xgb.XGBRegressor(**kw)


CFG = {  # имя: (h, глубина, число деревьев или потолок ES, период переобучения, ES?, признаки, годы)
    "h22kc": (22, 3, 51, 2, True, ["rv_m0"], range(2017, 2026)),
    "h1s1": (1, 8, 120, 1, False, None, range(2017, 2026)),
    "h1d6": (1, 6, 764, 1, True, None, range(2017, 2022)),   # T2S3.D6 (ES, глубина 6), dev
    "h1r2": (1, 8, 764, 2, True, None, range(2017, 2022)),   # T2S3.R2 (ES, переобучение раз в 2 года), dev
    "h1g120": (1, 8, 120, 1, False, None, range(2017, 2022)),  # T2S3.G120 dev (зёрна 42, 43, 44)
}


def run(kind: str, nj: int, seed: int = 42):
    h, depth, cap, refit, use_es, cols, years = CFG[kind]
    cx = C.Ctx(h, "mix", False, h != 1, scope="full")
    par = hp(h, depth)
    t = np.log(cx.y + 1e-10)
    ok = np.isfinite(t)
    X = cx.X if cols is None else cx.X[:, [cx.cols.index(c) for c in cols]]
    yr, tp = cx.year, cx.tp
    models, parts, log = {}, [], []
    for Y in years:
        A = 2017 + (Y - 2017) // refit * refit
        if A not in models:
            t0 = time.perf_counter()
            if use_es:  # ES: обучение t+ <= 31.12.(A-2), блок валидации = год A-1 (t+ <= 31.12.(A-1)); блок в обучение не входит
                tr = np.flatnonzero((tp <= E(A - 2)) & ok)
                va = np.flatnonzero((yr == A - 1) & (tp <= E(A - 1)) & ok)
                assert tp[tr].max() <= E(A - 2) and tp[va].max() <= E(A - 1) and not np.intersect1d(tr, va).size
                m = model(par, seed, cap, nj, True)
                m.fit(X[tr], t[tr], eval_set=[(X[va], t[va])], verbose=False)
                n = int(m.best_iteration) + 1
                log.append({"anchor": A, "n_train": len(tr), "n_val": len(va), "max_tp_train": str(tp[tr].max())[:10], "max_tp_val": str(tp[va].max())[:10], "trees": n, "es": True})
            else:  # без ES и блока: все закрытые пары t+ <= 31.12.(A-1), ровно 120 деревьев
                tr = np.flatnonzero((tp <= E(A - 1)) & ok)
                assert tp[tr].max() <= E(A - 1)
                m = model(par, seed, cap, nj, False)
                m.fit(X[tr], t[tr], verbose=False)
                n = cap
                log.append({"anchor": A, "n_train": len(tr), "n_val": 0, "max_tp_train": str(tp[tr].max())[:10], "max_tp_val": "", "trees": n, "es": False})
            models[A] = (m, n)
            d = m.get_booster().trees_to_dataframe()
            log[-1]["leaves"] = int(((d["Feature"] == "Leaf") & (d["Tree"] < n)).sum())  # число листьев первых n деревьев (43)
            log[-1]["fit_sec"] = round(time.perf_counter() - t0, 3)
        m, n = models[A]
        te = np.flatnonzero(yr == Y)
        assert ok[te].all()
        f = np.clip(np.exp(m.predict(X[te], iteration_range=(0, n))), 1e-10, None)
        parts.append(pd.DataFrame({"date": cx.date[te], "ticker": cx.ticker[te], "step": Y, "y": cx.y[te], "F": f, "trees": n}))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(log), cx


if __name__ == "__main__":
    kind, nj, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    df, log, _ = run(kind, nj, int(sys.argv[4]) if len(sys.argv) > 4 else 42)
    df.to_parquet(out)
    print(log.to_string())
    print(kind, "n_jobs", nj, "строк", len(df))
