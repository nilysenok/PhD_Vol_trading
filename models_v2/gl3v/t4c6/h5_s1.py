"""Р5-C6H5: коэффициенты S1 h1 (HAR, 3 регрессора ln RV окон d/w/m, пул, расширяющееся окно, МНК) по шагам — вход рекурсии AG.

Цикл шагов повторяет `t1s.s_calc.base_forecast` (cand S1: har3, pool): те же `engine.cfg_full`, `wf.split`, `fit.fit`; чужие модули не правятся — только импорт.
Отличие одно: сохраняются коэффициенты шага ((coef, intercept)), а не только прогноз. Прогноз — `X @ coef + intercept`, как `fit.predict` пула.
Только dev: шаги 2016 (прогрев), 2017–2021; панель режется отсечкой `data.load("dev")`. Без регистрации и счёта (83).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1s import s_calc as S


def s1_models(p: pd.DataFrame, scope: str = "dev") -> tuple:
    """({шаг Y: (coef, intercept)}, кадр прогнозов date, ticker, step, lnf). Прогноз на строках теста шага — как у `base_forecast` (проверяется побитно тестом)."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": "pool"})
    X, ok = S.x_of(p, "har3")
    pr = data.pairs(p, 1)
    tk = p["ticker"].to_numpy()
    models, rows = {}, []
    for y in [2016] + list(wf.STEPS[scope]):
        st = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
        if not len(st.test):
            continue
        tr, _ = engine._train_idx(cfg, st, pr, None, y)
        tr = tr[ok[tr]]
        mod = fit.fit(X[tr], np.log(pr.loc[tr, "y"].to_numpy() + 1e-10), tk[tr], "pool", None)
        coef, ic = mod["pool"]
        models[y] = (coef, ic)
        te = st.test
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "lnf": X[te] @ coef + ic}))
    return models, pd.concat(rows, ignore_index=True)
