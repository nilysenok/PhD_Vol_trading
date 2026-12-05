"""Общие функции п. 5–6 проверки T17: сохранённые прогнозы ячеек → потери T2p = exp(ŷ + 0,25·s2_tr); окна full / 2019 / dev.
Окна: full = даты прогноза 2017–2025 (цель <= 31.12.2025); 2019 = даты прогноза 2019; dev = даты 2017–2021 и t⁺ <= 31.12.2021. Строки rv <= 0 не входят."""
import numpy as np, pandas as pd
from lib17 import *

C = 0.25


def load(stage, h):
    parts = []
    for Y in range(2017, 2026):
        for t in TK:
            q = pd.read_parquet(CELLS / stage / f"{t}_h{h}_{Y}.parquet")
            q["anchor"] = Y
            parts.append(q)
    d = pd.concat(parts, ignore_index=True)
    d["date"], d["tdate"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tdate"])
    return d


def losses(d, c=C):
    out = d[d["rv"] > 0].copy()
    fc = np.clip(np.exp(out["yhat"].astype(float) + c * out["s2_tr"].astype(float)), EPS, None)
    r = out["rv"] / fc
    out["L"] = r - np.log(r) - 1
    out["year"] = out["date"].dt.year
    return out


def wins(L):
    return {"full": L, "2019": L[L["year"] == 2019], "dev": L[(L["year"] <= 2021) & (L["tdate"] <= pd.Timestamp("2021-12-31"))]}


def num(s):
    return float(str(s).replace(",", ".").replace("+", "")) if str(s) not in ("", "nan") else np.nan
