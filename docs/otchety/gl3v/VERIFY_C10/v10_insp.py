"""VERIFY_C10: разведка структуры рядов автора (только чтение)."""
import json
import pickle
from pathlib import Path

import pandas as pd

T4 = Path(__file__).resolve().parents[4] / "data/regen/gl3v/T4"
o = pickle.loads((T4 / "T4C10H1.unit_h1_O.pkl").read_bytes())
print(type(o), list(o.keys()) if isinstance(o, dict) else "")
u = o["u"] if "u" in o else o
print(list(u.keys()))
for k, v in u.items():
    if isinstance(v, dict):
        print(k, {a: (type(b).__name__, getattr(b, "shape", None)) for a, b in v.items()})
    elif hasattr(v, "shape"):
        print(k, v.shape)
    else:
        print(k, str(v)[:300])
print(u["key"].head(3), u["key"].dtypes)
f = pd.read_parquet(T4 / "T4C10H1.F.full_h1.parquet")
print(f.shape, f.dtypes, f.head(3))
print(json.loads((T4 / "T4C10H1.C2k.full_h1.json").read_text()))
o22 = pickle.loads((T4 / "T4C10H22.unit_h22_O.pkl").read_bytes())
u22 = o22["u"] if "u" in o22 else o22
print(list(u22.keys()), {a: getattr(b, "shape", None) for a, b in u22["series"].items()})
