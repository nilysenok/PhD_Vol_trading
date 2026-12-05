"""Проверка снимка без материализации строк: число строк по метаданным parquet и максимум даты по статистике групп строк. Запуск: python3 p0_snimok.py"""
import pyarrow.parquet as pq
from lib16 import MAT

f = pq.ParquetFile(MAT)
print("строк всего (метаданные):", f.metadata.num_rows, "; групп:", f.metadata.num_row_groups)
i = f.schema_arrow.get_field_index("date")
mx = max(f.metadata.row_group(g).column(i).statistics.max for g in range(f.metadata.num_row_groups))
print("максимум date по статистике:", mx)
