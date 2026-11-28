import sys
import pyarrow.parquet as pq
import pandas as pd, numpy as np, scipy
print(sys.version, pd.__version__, np.__version__, scipy.__version__)
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
for p in ["data/regen/gl3v/KAL/KAL.HARJ.KL1.full.h1.parquet", "data/regen/gl3v/KAL/KAL.XGB.KL2.full.h1.parquet",
          "data/regen/gl3v/T3/T3c5.F2f.full.h1.s0.parquet", "data/regen/gl3v/KAL/KAL.GRU.KL1.full.h22.parquet",
          "data/regen/gl3v/U/T2U.Kv_h22_s42.parquet", "data/regen/gl3v/T4/T4C4K.full_h1.parquet",
          "data/regen/gl3v/T1/T1-FULL-FINAL_h22.parquet", "moex_volatility/data/features/features_all.parquet"]:
    f = pq.ParquetFile(R + p)
    print(p, f.metadata.num_rows, f.schema_arrow.names[:12])
