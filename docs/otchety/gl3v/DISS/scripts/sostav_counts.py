"""Число строк по тикеру в features_all (только столбец ticker), имена столбцов со словом GAZP/ROSN/GMKN (только схема)."""
import collections
import pyarrow.parquet as pq

P = "moex_volatility/data/features/features_all.parquet"
f = pq.ParquetFile(P)
names = f.schema_arrow.names
print("столбцов", len(names), "с GAZP/ROSN/GMKN/lead:", [n for n in names if any(k in n for k in ("GAZP", "ROSN", "GMKN", "lead"))][:20])
cnt = collections.Counter(pq.read_table(P, columns=["ticker"]).column("ticker").to_pylist())
for t, n in sorted(cnt.items()):
    print(t, n)
print("строк", sum(cnt.values()))
