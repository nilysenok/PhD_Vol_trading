"""Снимок и схемы без материализации строк: число строк, максимум даты, столбцы с объёмом в матрице / features_all / features_pit_v3.
Запуск: python3 p0_snimok.py"""
import pyarrow.parquet as pq
from pathlib import Path

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
for f in ["data/regen/gl3v/XGBTIK/matrica_234.parquet", "moex_volatility/data/features/features_all.parquet", "data/regen/features_pit_v3.parquet"]:
    p = R / f
    if not p.exists():
        print(f, "нет файла")
        continue
    pf = pq.ParquetFile(p)
    names = pf.schema_arrow.names
    i = names.index("date")
    mx = max(pf.metadata.row_group(g).column(i).statistics.max for g in range(pf.metadata.num_row_groups))
    print(f, "строк", pf.metadata.num_rows, "; max date (статистика)", mx, "; столбцы vol*:", [c for c in names if "vol" in c.lower()])
