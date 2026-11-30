"""C11-B (arhitektor, Р7-ARH-B): состав единиц C7/C8/C9 h5 и full-файлов — имена рядов и столбцов. Только чтение, stdout."""
from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[7]
T4 = ROOT / "data/regen/gl3v/T4"
for fn in ("T4C7H5.unit_h5_O.pkl", "T4C8H5.unit_h5_O.pkl", "T4C9H5.unit_h5_O.pkl", "T4C8H1.unit_h1_O.pkl"):
    o = pickle.load(open(T4 / fn, "rb"))
    u = o.get("u", o)
    k = u["key"]
    print(fn, "| key", list(k.columns), len(k), "| date ≤", pd.to_datetime(k["date"]).max().date(), "tp ≤", pd.to_datetime(k["tp"]).max().date())
    print("   series:", list(u["series"].keys()))
    print("   col:", list(u.get("col", {}).keys()), "| прочее:", [x for x in u.keys() if x not in ("key", "series", "col")])
import pyarrow.parquet as pq  # noqa: E402

for fp in (ROOT / "moex_volatility/data/features/features_all.parquet", ROOT / "data/regen/features_pit_v3.parquet"):
    nm = pq.read_schema(fp).names
    print(fp.name, len(nm), [c for c in nm if any(s in c.lower() for s in ("rvi", "imoex", "close", "vix", "ret"))][:60])
for fn in ("T4C7H5.ANC.full_h5.parquet", "T4C8H5.F.full_h5.parquet", "T4C9H5.F.full_h5.parquet", "T4C8H1.F.full_h1.parquet"):
    d = pd.read_parquet(T4 / fn)
    print(fn, list(d.columns), len(d), "date ≤", pd.to_datetime(d["date"]).max().date(), "tp ≤", pd.to_datetime(d["tp"]).max().date())
