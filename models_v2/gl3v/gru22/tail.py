"""Концентрация потерь 2022 года в немногих днях и уровень прогноза до шока (диагностика, сырые ряды h22, только чтение)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TOPS = (50, 200, 1000)
PRE = ("2022-01-03", "2022-02-18")  # даты до шока 24.02.2022 (даты d, не цели)


def _common(V: dict) -> pd.DataFrame:
    """Общий кадр 2022: по моделям средний по зёрнам ln F, e = ln(y/F) и QLIKE строки."""
    base = None
    for m in sorted({k[0] for k in V}):
        lst = V[(m, "raw")]
        d = lst[0][["date", "ticker", "tp"]].copy()
        lf = np.mean([np.log(x["f"].to_numpy()) for x in lst], axis=0)
        e = np.mean([np.log(x["y"].to_numpy() / x["f"].to_numpy()) for x in lst], axis=0)
        q = np.mean([x["y"].to_numpy() / x["f"].to_numpy() - np.log(x["y"].to_numpy() / x["f"].to_numpy()) - 1.0 for x in lst], axis=0)
        d[f"lf_{m}"], d[f"e_{m}"], d[f"q_{m}"] = lf, e, q
        base = d if base is None else base.merge(d, on=["date", "ticker", "tp"])
    return base[base["date"].dt.year == 2022].reset_index(drop=True)


def tail2022(V: dict) -> pd.DataFrame:
    """По моделям: доля суммарной потери 2022 на k худших строках (худшие по среднему QLIKE моделей), средняя e на них; ln F до шока."""
    b = _common(V)
    models = sorted({k[0] for k in V})
    q = b[[f"q_{m}" for m in models]]
    order = q.mean(axis=1).sort_values(ascending=False).index
    pre = b[(b["date"] >= PRE[0]) & (b["date"] <= PRE[1])]
    rows = []
    for m in models:
        r = {"model": m, "pre_shock_lnF": float(pre[f"lf_{m}"].mean()), "pre_shock_e": float(pre[f"e_{m}"].mean()), "n_rows_2022": len(b)}
        for k in TOPS:
            top = b.loc[order[:k]]
            r[f"top{k}_loss_share"] = float(top[f"q_{m}"].sum() / b[f"q_{m}"].sum())
            r[f"top{k}_mean_e"] = float(top[f"e_{m}"].mean())
        rows.append(r)
    return pd.DataFrame(rows)
