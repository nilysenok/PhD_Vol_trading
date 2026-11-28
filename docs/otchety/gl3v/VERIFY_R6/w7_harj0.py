"""Р5-VER6: разведка — столбцы панели features_all (есть ли скачки J / BV), только чтение схемы."""
import pyarrow.parquet as pq

import w1_core as C

f = pq.ParquetFile(C.R / "moex_volatility/data/features/features_all.parquet")
print([c for c in f.schema.names if any(s in c.lower() for s in ("jump", "bv", "rv", "bpv", "rq"))][:40])
print(len(f.schema.names), "столбцов")
