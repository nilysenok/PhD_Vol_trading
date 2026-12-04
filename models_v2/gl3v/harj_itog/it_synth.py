"""HARJ-ITOG: синтетическая панель с известным ответом (только для тестов). 17 бумаг, рабочие дни 09.06.2014–31.12.2019, RV и скачок независимы; цель строки — точно корневая линейная функция признаков
спецификации `K5.k1-N-W6`. Закон A действует, если дата цели не в 2018 году; закон B (другие коэффициенты) — если дата цели в 2018. Тогда правильный отдельный прогон 2019 обучается на законе A и
попадает в факт точно (QLIKE = 0 на строках без замены фильтром), а любая примесь пар с целью в 2018 или строк 2018 года ломает совпадение."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from models_v2.gl3v.t1 import feat

from . import it_spec as S

LAW_A = (0.010, 0.30, 0.25, 0.20, 0.15)  # a, b_d, b_w, b_m, g
LAW_B = (0.200, 0.90, 0.10, 0.60, 0.50)


def panel(seed: int = 7, last: str = "2019-12-31", tickers=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2014-06-09", last)
    parts = []
    for t in tickers or S.TICKERS:
        d = pd.DataFrame({"date": days, "ticker": t, "rv": rng.uniform(1e-3, 2e-3, len(days)), "close": 100.0})
        for c in feat.JB:
            d[c] = rng.uniform(1e-4, 4e-4, len(days))
        parts.append(d)
    p = pd.concat(parts, ignore_index=True)
    X, _ = D.design(p, S.SELECTED)
    for h in S.HORIZONS:
        tp = p.groupby("ticker", sort=False)["date"].shift(-h)
        a, b = np.array(LAW_A), np.array(LAW_B)
        lin = lambda c: c[0] + X @ c[1:]  # noqa: E731
        z = np.where(tp.dt.year == 2018, lin(b), lin(a))
        y = np.where(tp.notna(), z ** 2, np.nan)
        p[f"y{h}"], p[f"yc{h}"], p[f"tp{h}"] = y, y, tp
    return p.reset_index(drop=True)
