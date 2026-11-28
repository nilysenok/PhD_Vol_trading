"""Р4-V п.2 (доп.): М17 full h22 каналов H, X, L из исходных файлов; сверка с C3_FULL.csv (B0=F=L). Строки с t⁺ 2026 отсекаются при чтении."""
import numpy as np, pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/"
CUT = pd.Timestamp("2025-12-31")


def rd(p, ycol, fcol):
    d = pd.read_parquet(R + p)
    d["date"] = pd.to_datetime(d["date"])
    return d, ycol, fcol


h, y, f = rd("T1/T1-FULL-FINAL_h22.parquet", "y", "f")
print("H cols", list(h.columns))
tpc = [c for c in h.columns if c in ("tp", "t_plus")]
h = h[(h.date <= CUT) & (h.date >= "2017-01-01")]
if tpc:
    h = h[pd.to_datetime(h[tpc[0]]) <= CUT]
h = h[h.y > 0].set_index(["date", "ticker"]).sort_index()
xs = []
for s in (42, 43, 44):
    d = pd.read_parquet(R + f"U/T2U.Kv_h22_s{s}.parquet"); d["date"] = pd.to_datetime(d["date"])
    xs.append(d.set_index(["date", "ticker"])["F"])
X = pd.concat([np.log(x) for x in xs], axis=1).mean(axis=1)
L = pd.read_parquet(R + "T3/T3c3.F3.full.h22.s0.parquet"); L["date"] = pd.to_datetime(L["date"]); L = L.set_index(["date", "ticker"])["f"]
idx = h.index
print("ключей H", len(idx), "X в ключах", int(X.index.isin(idx).sum()), "L в ключах", int(L.index.isin(idx).sum()))
F = {"H": h["f"], "X": np.exp(X.reindex(idx)), "L": L.reindex(idx)}
yy = h["y"]
out = {}
for k, v in F.items():
    q = yy / v - np.log(yy / v) - 1
    out[k] = q.groupby("ticker").mean().mean()
print("M17 full h22 (мой):", {k: round(v, 5) for k, v in out.items()})
ref = pd.read_csv("/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/T4/C3/C3_FULL.csv")
print(ref[ref.h == 22][["series", "m17_full"]].round(5).to_string())
