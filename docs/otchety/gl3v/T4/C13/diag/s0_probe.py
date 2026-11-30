"""C13 разведка (arhitektor, Р8-ARHX): схемы файлов и границы дат; строки не читаются, кроме мин/макс дат с фильтром ≤ 2025-12-31."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "2"
import pyarrow.parquet as pq  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
G = ROOT / "data/regen/gl3v"
FILES = [
    "T4/T4C9H5.F.full_h5.parquet", "T4/T4C9H22.F.full_h22.parquet", "T4/T4C8H5.F.full_h5.parquet",
    "T4/T4C10H1.F.full_h1.parquet", "T4/T4C8H1.F.full_h1.parquet", "T4/T4C12H5.F5s.full_h5.parquet",
    "KAL/KAL.HARC.KL1.full.h5.parquet", "KAL/KAL.HARC.KL1.dev.h5.parquet", "KAL/KAL.GRU.KL1.full.h22.parquet",
    "KAL/KAL.GRU.KL1.dev.h22.parquet", "KAL/KAL.LSTM.KL1.full.h22.parquet", "T1/T1-C3B-HARC-F_h5.parquet",
    "KAL/KAL.GRU.KL1.full.h5.parquet",
]
for f in FILES + sys.argv[1:]:
    p = G / f
    if not p.exists():
        print(f, "НЕТ")
        continue
    md = pq.ParquetFile(p)
    print(f, md.metadata.num_rows, md.schema_arrow.names)
