"""C12 (arhitektor, Р7-ARH12): разведка состава единиц гибрида C8–C10 (только dev-единицы, только печать ключей)."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[6]
T4 = ROOT / "data/regen/gl3v/T4"
for fn in ("T4C8H1.unit_h1_O.pkl", "T4C8H5.unit_h5_O.pkl", "T4C8H22.unit_h22_O.pkl", "T4C9H5.unit_h5_O.pkl",
           "T4C9H22.unit_h22_O.pkl", "T4C10H1.unit_h1_O.pkl", "T4C10H22.unit_h22_O.pkl"):
    d = pickle.load(open(T4 / fn, "rb"))
    u = d.get("u", d)
    k = u["key"]
    print(fn, "top:", list(d.keys())[:12])
    print("  u keys:", list(u.keys())[:20])
    print("  key cols:", list(k.columns), len(k), pd.to_datetime(k["date"]).max(), pd.to_datetime(k["tp"]).max() if "tp" in k else None)
    s = u["series"]
    print("  series:", {c: (len(np.asarray(v)), float(np.nanmedian(np.asarray(v, float)))) for c, v in s.items()})
print("OK s0")
