"""C8 диагностика 0б: столбцы ключа единиц и снимков RFit — только чтение."""
from __future__ import annotations

import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
T4 = ROOT / "data/regen/gl3v/T4"

for name in ("T4C7H1.unit_h1_O.pkl", "T4C7H5.unit_h5_O.pkl", "T4C7H22.unit_h22_O.pkl", "T4C5H5.unit_h5_O.pkl", "T4C5H22.unit_h22_O.pkl"):
    u = pickle.load(open(T4 / name, "rb"))
    k = u["key"]
    print("=====", name, list(u["series"].keys()))
    print(k.head(3).to_string())
    print("d range", k.iloc[:, 1].min(), k.iloc[:, 1].max() if k.shape[1] > 1 else "")
    if "rfit" in u:
        r = u["rfit"].get("ANC")
        print(r.columns.tolist())
        print(r.tail(5).to_string())
    if "grid" in u:
        print("grid", u["grid"])
    if "diag" in u:
        print("diag", [d if not isinstance(d, dict) else {kk: d[kk] for kk in list(d)[:6]} for d in u["diag"]])
