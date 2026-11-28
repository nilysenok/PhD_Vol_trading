"""Р4-V2: осмотр сохранённых рядов T1S.S1 и панели (только чтение)."""
import pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
for f in ["T1/T1s.S1.KL0.dev.h1.parquet", "T1/T1s.S1.KL1.dev.h1.parquet", "T1/T1s.S1.KL1.full.h1.parquet", "T1/T1s.S1.KL1.dev.h5.parquet"]:
    d = pd.read_parquet(R + "data/regen/gl3v/" + f)
    print(f, d.shape, list(d.columns), d.date.min(), d.date.max(), d.tp.max())
p = pd.read_parquet(R + "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"])
print(p.shape, p.date.min(), p.date.max(), p.ticker.nunique(), p.rv.isna().sum(), (p.rv <= 0).sum())
