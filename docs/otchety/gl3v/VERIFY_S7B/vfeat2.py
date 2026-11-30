"""Разбор расхождений jump и rv_d0 между матрицей Ctx и сырой панелью (служебный файл проверяющего)."""
import numpy as np
import pandas as pd

from slib import *  # noqa: F401,F403
from vxlib import C, make_ctx  # noqa: F401

RAW = raw_file()
raw_nofill = RAW[RAW["ticker"].isin(T17)].sort_values(["ticker", "date"]).reset_index(drop=True)
df = load("full", RAW)
cx = make_ctx(5)
mat = pd.DataFrame({"date": pd.to_datetime(cx.date), "ticker": cx.ticker, "jump_c": cx.X[:, cx.cols.index("jump")].astype(np.float64), "rv_c": cx.X[:, cx.cols.index("rv_d0")].astype(np.float64)})
m = mat.merge(df[["date", "ticker", "rv", "jump"]], on=["date", "ticker"]).merge(raw_nofill[["date", "ticker", "rv", "jump"]].rename(columns={"rv": "rv_raw", "jump": "jump_raw"}), on=["date", "ticker"])
bad = m[np.abs(m["jump_c"] / m["jump"].replace(0, np.nan) - 1) > 1e-6]
print("строк с расхождением jump:", len(bad), "из", len(m))
print("из них jump в сырых NaN:", int(bad["jump_raw"].isna().sum()), "; значения Ctx у них (уникальных):", bad["jump_c"].round(10).nunique(), bad["jump_c"].round(10).value_counts().head(3).to_dict())
print("моя медианная подстановка:", bad["jump"].round(10).value_counts().head(3).to_dict())
print("доля NaN jump в сырых по годам:", raw_nofill.assign(y=raw_nofill["date"].dt.year).groupby("y")["jump"].apply(lambda x: x.isna().mean()).round(3).to_dict())
nb = m[(m["jump_raw"].notna()) & (np.abs(m["jump_c"] - m["jump_raw"]) > 1e-6 * np.abs(m["jump_raw"]).clip(1e-12))]
print("расхождения при НЕ-NaN сырых jump:", len(nb))
bad2 = m[np.abs(m["rv_c"] - m["rv"]) > 1e-6 * m["rv"].abs().clip(1e-12)]
print("rv_d0 расхождения:", len(bad2)); print(bad2[["date", "ticker", "rv_c", "rv", "rv_raw"]].to_string())
