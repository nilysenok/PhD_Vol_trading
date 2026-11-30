"""VERIFY_S7B: независимое переобучение XGBoost h1 и h5 по спецификации карточки `S5_CARD.md` (свои окна, ES, якоря, утверждения PIT).
Модули листа (`t2s5`, `t3s4`, `t1s7`) не импортируются. Движок матрицы пар — `t2.ctx.Ctx` (закрытый, прежних циклов; от порядка строк зависит subsample XGBoost),
гиперпараметры — json диссертации (`moex_volatility/models/xgboost/params_h*.json`) и литерал H0 (текст `t2/spec.py`). Данные ≥ 2026-03-02 не читаются (Ctx: scope full, CUT 2026-02-27)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
RG = ROOT / "data/regen/gl3v"
sys.path.insert(0, str(ROOT))
from models_v2.gl3v.t2 import ctx as C  # noqa: E402  (движок матрицы пар прежних циклов)

DROP = ("n_estimators", "early_stopping_rounds", "n_jobs", "random_state", "verbosity", "tree_method", "max_bin")
H0 = {"max_depth": 6, "learning_rate": 0.04, "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 20, "reg_alpha": 0.1, "reg_lambda": 1.0, "gamma": 0.0}  # литерал из t2/spec.py
E = lambda y: np.datetime64(f"{int(y)}-12-31")  # noqa: E731
HARJ_D0 = ["rv_d0", "rv_w0", "rv_m0", "jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22"]  # состав из карточки: «ядро HAR-J h5»
SMALL = {"F8": HARJ_D0, "F7": [c for c in HARJ_D0 if c != "jump_annualized"], "F4": ["rv_d0", "rv_w0", "rv_m0", "jump"], "F3": ["rv_d0", "rv_w0", "rv_m0"]}


def hp(h: int, depth: int, kind: str) -> dict:
    base = dict(H0) if kind == "h0" else {k: v for k, v in json.loads((ROOT / f"moex_volatility/models/xgboost/params_h{h}.json").read_text()).items() if k not in DROP}
    return {**base, "max_depth": depth}


def model(par, seed, n, nj, es):
    kw = dict(tree_method="hist", max_bin=256, n_jobs=nj, verbosity=0, random_state=int(seed), n_estimators=int(n), **par)
    if es:
        kw["early_stopping_rounds"] = 50
    return xgb.XGBRegressor(**kw)


def make_ctx(h):
    return C.Ctx(h, "mix", h == 1, h != 1, scope="full")


def run(cx, cols, par, cap, fixed, refit, seed, nj=2, years=range(2017, 2026), mut=None):
    """Ряд F по шагам years. Якорь A = 2017 + ⌊(Y−2017)/refit⌋·refit.
    ES (fixed=None): обучение — пары с t⁺ ≤ 31.12.(A−2), блок ES — год даты A−1 с t⁺ ≤ 31.12.(A−1); блок в обучение не входит (№ 99); потолок cap, patience 50.
    fixed=n: без ES, обучение — все пары с t⁺ ≤ 31.12.(A−1), ровно n деревьев (№ 228).
    mut: 'year_of_date' — обучение по году даты вместо t⁺; 'es_in_train' — блок ES добавлен в обучение; 'shuffle' — порядок строк по (дата, бумага)."""
    t = np.log(cx.y + 1e-10)
    ok = np.isfinite(t)
    X = cx.X[:, [cx.cols.index(c) for c in cols]]
    yr, tp = cx.year, cx.tp
    order = None
    if mut == "shuffle":
        order = np.lexsort((cx.ticker, cx.date))
        X, t, ok, yr, tp = X[order], t[order], ok[order], yr[order], tp[order]
    models, parts, log = {}, [], []
    for Y in years:
        A = 2017 + (Y - 2017) // refit * refit
        if A not in models:
            t0 = time.perf_counter()
            if fixed is None:
                if mut == "year_of_date":
                    tr = np.flatnonzero((yr <= A - 2) & ok)
                else:
                    tr = np.flatnonzero((tp <= E(A - 2)) & ok)
                va = np.flatnonzero((yr == A - 1) & (tp <= E(A - 1)) & ok)
                if mut == "es_in_train":
                    tr = np.union1d(tr, va)
                else:
                    assert not np.intersect1d(tr, va).size, "блок ES входит в обучение (№ 99)"
                if mut is None:
                    assert tp[tr].max() <= E(A - 2) and tp[va].max() <= E(A - 1)
                m = model(par, seed, cap, nj, True)
                m.fit(X[tr], t[tr], eval_set=[(X[va], t[va])], verbose=False)
                n = int(m.best_iteration) + 1
                nva = len(va)
            else:
                tr = np.flatnonzero((tp <= E(A - 1)) & ok) if mut != "year_of_date" else np.flatnonzero((yr <= A - 1) & ok)
                if mut is None:
                    assert tp[tr].max() <= E(A - 1)
                m = model(par, seed, fixed, nj, False)
                m.fit(X[tr], t[tr], verbose=False)
                n, nva = fixed, 0
            d = m.get_booster().trees_to_dataframe()
            log.append({"anchor": A, "seed": seed, "n_train": len(tr), "n_val": nva, "max_tp_train": str(tp[tr].max())[:10], "trees": n, "leaves": int(((d["Feature"] == "Leaf") & (d["Tree"] < n)).sum()),
                        "fit_sec": round(time.perf_counter() - t0, 2)})
            models[A] = (m, n)
        m, n = models[A]
        te = np.flatnonzero(yr == Y)
        f = np.clip(np.exp(m.predict(X[te], iteration_range=(0, n))), 1e-10, None)
        yy = (cx.y if order is None else cx.y[order])[te]
        dd = (cx.date if order is None else cx.date[order])[te]
        tt = (cx.ticker if order is None else cx.ticker[order])[te]
        parts.append(pd.DataFrame({"date": dd, "ticker": tt, "step": Y, "y": yy, "F": f, "trees": n}))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(log)


def read(path):
    d = pd.read_parquet(RG / path)
    d["date"] = pd.to_datetime(d["date"])
    return d


def author_series(stem_dev, stem_add=None):
    d = read(stem_dev)
    if stem_add:
        d = pd.concat([d, read(stem_add)], ignore_index=True)
    return d


def cmp(mine, auth, label, col="F"):
    m = mine.merge(auth[["date", "ticker", col]], on=["date", "ticker"], how="outer", suffixes=("", "_a"), indicator=True)
    both = m[m["_merge"] == "both"]
    x, z = both[col].to_numpy(np.float64), both[f"{col}_a"].to_numpy(np.float64)
    return {"сравнение": label, "строк_моих": len(mine), "строк_автора": len(auth), "общих": len(both), "только_мои": int((m["_merge"] == "left_only").sum()), "только_автора": int((m["_merge"] == "right_only").sum()),
            "побитно": bool((x == z).all()), "макс_отн_разн": float(np.max(np.abs(x / z - 1))), "макс_abs_dlnF": float(np.max(np.abs(np.log(x) - np.log(z))))}
