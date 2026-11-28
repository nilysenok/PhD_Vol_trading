"""Р4-V2 п.3: печатные RMSE/MAE (×10⁴) на уровнях RV по сохранённым рядам диссертации (старый код не используется)."""
import numpy as np, pandas as pd
P = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/moex_volatility/data/predictions/walk_forward/"
printed = {("har", 1): (57.02, 3.99), ("hybrid_adaptive", 1): (56.50, 3.88), ("har", 5): (57.70, 4.31), ("hybrid_adaptive", 5): (57.69, 4.50),
           ("har", 22): (57.79, 4.55), ("hybrid_adaptive", 22): (57.78, 4.77)}
for (m, h), (pr, pm) in printed.items():
    d = pd.read_parquet(P + f"{m}_h{h}_annual.parquet")
    if (m, h) == ("har", 1):
        print("колонки:", list(d.columns), len(d))
    c = [x for x in d.columns if x in ("rv_actual", "y_true", "rv")][0]; f = [x for x in d.columns if "pred" in x][0]
    d["date"] = pd.to_datetime(d["date"]); d = d[(d.date >= "2017-01-01") & (d.date <= "2025-12-31")]
    e = d[c] - d[f]
    rm, ma = 1e4 * np.sqrt((e ** 2).mean()), 1e4 * e.abs().mean()
    # по бумагам (другая агрегация), по логарифмам (диагностика)
    tk = [x for x in d.columns if x in ("ticker", "symbol", "secid")][0]
    rm_t = 1e4 * np.sqrt((e ** 2).groupby(d[tk]).mean()).mean()
    print(f"{m:16s} h{h:2d} n={len(d)} cols=({c},{f}) RMSE {rm:.4f} (печать {pr:.2f}, округл. {round(rm,2)}) MAE {ma:.4f} (печать {pm:.2f}, округл. {round(ma,2)})  | RMSE по бумагам {rm_t:.2f}")
