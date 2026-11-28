import pyarrow.parquet as pq
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
for p in ["data/regen/gl3v/M7/M7-GRU-full_h22.parquet", "data/regen/gl3v/KAL/KAL.GRU.KL1.full.h22.parquet"]:
    f = pq.ParquetFile(R + p)
    print(p, f.metadata.num_rows, f.schema_arrow.names)
import pandas as pd
d = pd.read_parquet(R + "data/regen/gl3v/KAL/KAL.GRU.KL1.full.h22.parquet", filters=[("date", "<=", pd.Timestamp("2018-03-01"))])
print(d.head(8)); print(d[d.date == d.date.max()].head(3))
m = pd.read_parquet(R + "data/regen/gl3v/M7/M7-GRU-full_h22.parquet", filters=[("date", "<=", pd.Timestamp("2018-03-01"))])
print(m.head(5))
