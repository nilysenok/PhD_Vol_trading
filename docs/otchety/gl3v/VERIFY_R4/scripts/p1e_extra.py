"""Р4-V п.1: строки источников, не попавшие в кадр 39 471: причина."""
import numpy as np, pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/"
d = pd.read_parquet(R + "T4/T4C3H1.full_h1_O.parquet")
k = set(zip(d.date, d.ticker))
CUT = pd.Timestamp("2025-12-31")
h = pd.read_parquet(R + "KAL/KAL.HARU.KL1.full.h1.parquet"); h["date"] = pd.to_datetime(h.date); h["tp"] = pd.to_datetime(h.tp)
h = h[(h.date <= CUT) & (h.date >= "2017-01-01")]
miss = h[[(a, b) not in k for a, b in zip(h.date, h.ticker)]]
print("H(HARU) строк в окне по дате", len(h), "вне кадра", len(miss), "причины: rv<=0:", int((miss.rv <= 0).sum()), " tp>2025-12-31:", int((miss.tp > CUT).sum()),
      " прочее:", int(((miss.rv > 0) & (miss.tp <= CUT)).sum()))
print("rv среди вне кадра:", miss.rv.round(8).tolist()[:6])
# строки с rv<=0 и в целом панели: протокол говорит 4
print("rv<=0 во всём файле:", int((pd.read_parquet(R + "KAL/KAL.HARU.KL1.full.h1.parquet").rv <= 0).sum()))
# 17 последних строк: tp в 2026 (даты, tp не печатаем)
print("строк с tp>cut по бумагам:", miss[miss.tp > CUT].groupby("ticker").size().sum())
