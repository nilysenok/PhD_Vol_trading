"""Р3-T2H, h = 22: какие признаки несёт модель шага 2022 (T2-FULL: split p1, HP json, ранняя остановка) и как выглядят они у HYDR на датах 01.01–28.02.2022.

Одно зерно (42), один шаг (Y = 2022), модель переобучается ровно так, как `steps.step` (карточка C1): обучение — пары с t⁺ ≤ 31.12.2020, валидация — год 2021.
Это диагностика, а не новый ряд: прогнозы не сохраняются и в оценку не входят. Z-оценка признака — относительно среднего и σ той же бумаги за 2017–2021.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t2 import ctx as C, steps
from models_v2.gl3v.t2.spec import Spec
from models_v2.gl3v.t2h import hydr

SEED, Y, TOP = 42, 2022, 10


def fit_importance(cx, sp: Spec) -> tuple:
    """(модель, число деревьев, Series gain-важности по именам признаков)."""
    t, valid = cx.target(sp.target)
    tr, va = cx.block(Y - 1, valid)
    m, n, _ = steps.fit_es(cx.X, t, tr, va, steps.hp_for(sp, cx.h, Y), SEED, steps.json_cap(cx.h))
    g = m.get_booster().get_score(importance_type="gain")
    imp = pd.Series({cx.cols[int(k[1:])]: v for k, v in g.items()}, dtype=float)
    return m, n, (imp / imp.sum()).sort_values(ascending=False)


def zscores(cx, cols: list) -> pd.DataFrame:
    """Z-оценки `cols` у бумаг на датах SHOCK_D: относительно 2017–2021 той же бумаги. Строки — бумаги, столбцы — признаки (среднее по датам)."""
    df = pd.DataFrame(cx.X[:, [cx.cols.index(c) for c in cols]], columns=cols)
    df["ticker"], df["date"] = cx.ticker, pd.to_datetime(cx.date)
    ref = df[df["date"].dt.year <= 2021].groupby("ticker")[cols]
    mu, sd = ref.mean().loc[df["ticker"]].to_numpy(), ref.std().loc[df["ticker"]].to_numpy()
    z = pd.DataFrame((df[cols].to_numpy() - mu) / sd, columns=cols, index=df.index)
    z["ticker"] = df["ticker"]
    win = df["date"].between(*hydr.SHOCK_D)
    return z[win].groupby("ticker")[cols].mean()


def market_wide(cx, names: list) -> list:
    """Признаки, одинаковые у всех бумаг в каждую дату (макро, индексы): не несут сведений о бумаге."""
    df = pd.DataFrame(cx.X[:, [cx.cols.index(c) for c in names]], columns=names)
    df["date"] = cx.date
    nu = df.groupby("date")[names].nunique(dropna=False).max()
    return [c for c in names if nu[c] <= 1]


def run() -> dict:
    sp = Spec(feat="mix", split="p1", hp="json", trees="es_json", target="abs", level="S0")
    cx = C.Ctx(22, sp.feat, sp.extra, sp.cols8, scope="full")
    _, n, imp = fit_importance(cx, sp)
    top = list(imp.index[:TOP])
    z = zscores(cx, top)
    mw = market_wide(cx, list(imp[imp > 0].index))
    _, valid = cx.target(sp.target)
    tr, _ = cx.block(Y - 1, valid)
    j = cx.cols.index("cpi_ru")
    tmax = float(np.nanmax(cx.X[tr, j]))
    return {"cpi_train_max": tmax, "cpi_test_min": float(np.nanmin(cx.X[cx.year == Y, j])), "cpi_test_in_range": float(np.mean(cx.X[cx.year == Y, j] <= tmax)),
            "n_trees": n, "n_used": int((imp > 0).sum()), "imp": imp.head(TOP), "z_hydr": z.loc[hydr.T], "z_others": z.drop(hydr.T).mean(),
            "z_others_sd": z.drop(hydr.T).std(), "n_features": len(cx.cols), "gain_market_wide": float(imp[mw].sum()),
            "n_market_wide": len(mw), "top_market_wide": [c for c in top if c in mw]}


if __name__ == "__main__":
    r = run()
    print(r["n_trees"], r["n_used"], r["n_features"])
    print(pd.DataFrame({"gain": r["imp"], "z_HYDR": r["z_hydr"], "z_oth": r["z_others"], "sd_oth": r["z_others_sd"]}).round(3))
    print(r["gain_market_wide"], r["n_market_wide"], r["top_market_wide"], np.isfinite(r["z_hydr"]).all())
