"""Р4-V п.1: PIT состояния D1: склад r2 (бары ≤ 2021) и full (бары ≤ 2025) — совпадение xD, xDr на общих (date, ticker) (будущие бары не меняют состояние дня)."""
import numpy as np, pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/T4/"
cols = ["date", "ticker", "xD", "xDr", "rvc", "e", "z2", "z3"]
a = pd.read_parquet(R + "C1_m10_tables.r2.parquet", columns=cols); b = pd.read_parquet(R + "C1_m10_tables.full.parquet", columns=cols)
for x in (a, b):
    x["date"] = pd.to_datetime(x["date"])
print("r2: строк", len(a), "max", a.date.max().date(), "| full: строк", len(b))
m = a.merge(b, on=["date", "ticker"], suffixes=("_r2", "_full"), validate="1:1")
print("общих ключей", len(m), "из r2", len(a), "; r2-ключей нет в full:", len(a) - len(m))
for c in ("xD", "xDr", "rvc", "e", "z2", "z3"):
    x, y = m[c + "_r2"].to_numpy(float), m[c + "_full"].to_numpy(float)
    both = np.isfinite(x) & np.isfinite(y)
    print(c, "max|diff|", float(np.max(np.abs(x[both] - y[both]))), "NaN-несовпадений:", int((np.isfinite(x) != np.isfinite(y)).sum()))
