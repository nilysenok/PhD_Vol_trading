"""Р4-DOC: сколько строк затронуто подстановкой Д4 (RV <= 0 -> последнее положительное) в признаках T1S.S1.
Читает только features_all.parquet, даты <= 2025-12-31 (фильтр при чтении). Ничего не пишет."""
import datetime as dt
import numpy as np
import pandas as pd

R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
TK = "AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR".split()
p = pd.read_parquet(R + "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"],
                    filters=[("date", "<=", dt.date(2025, 12, 31))])
p["date"] = pd.to_datetime(p["date"])
p = p[p.ticker.isin(TK)].sort_values(["ticker", "date"]).reset_index(drop=True)
bad = p.rv <= 0
p["rvp"] = p.rv.where(~bad).groupby(p.ticker, sort=False).ffill()
print("подстановок rv <= 0 (в кадре, даты <= 2025-12-31):", int(bad.sum()))
print(p[bad].groupby("ticker").date.apply(lambda s: [d.strftime("%Y-%m-%d") for d in s]).to_string())
g, gp = p.groupby("ticker", sort=False), p.groupby("ticker", sort=False)
diff = np.zeros(len(p), bool)
for col in ("rv", "rvp"):
    p["w_" + col] = gp[col].transform(lambda s: s.rolling(5).mean())
    p["m_" + col] = gp[col].transform(lambda s: s.rolling(22).mean())
ne = lambda a, b: ~np.isclose(a, b, rtol=1e-9, atol=0.0)  # скользящее среднее pandas копит дрейф ~1e-19: сравнение с допуском
diff = ne(p.rv, p.rvp) | ne(p.w_rv, p.w_rvp) | ne(p.m_rv, p.m_rvp)
diff &= p.m_rvp.notna()
p["y"] = g.rv.shift(-1)
for name, cut in (("full (даты 2017–2025)", "2017-01-01"), ("dev (даты 2017–2021)", "2017-01-01")):
    hi = pd.Timestamp("2025-12-31" if "full" in name else "2021-12-31")
    msk = diff & (p.date >= pd.Timestamp(cut)) & (p.date <= hi) & p.y.notna()
    print(name, "строк с изменившимися d/w/m при h=1:", int(msk.sum()), "по бумагам:", p[msk].groupby("ticker").size().to_dict())
