import pyarrow.parquet as pq
import pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/"
for p in ["T3/T3c3.NOES.h22.s42.parquet", "T3/T3c8.L1.h22.s42.parquet", "T3/T3c8.L1av.h22.s0.parquet", "T1/T1c8.A1.dev.h22.parquet", "T1/T1c8.B0.dev.h22.parquet",
          "T3/T3c3.F3.h22.s0.parquet"]:
    f = pq.ParquetFile(R + p)
    d = f.read().to_pandas()
    print(p, f.metadata.num_rows, list(d.columns), d["date"].min(), d["date"].max())
    print(d.head(2).to_string())
