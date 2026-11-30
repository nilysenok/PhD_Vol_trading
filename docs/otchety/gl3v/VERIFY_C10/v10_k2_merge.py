"""Склейка частей к2 в v10_k2_<scope>.pkl."""
import pickle
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
for scope in sys.argv[1:]:
    parts = sorted(H.glob(f"v10_k2_{scope}_*_*.pkl"), key=lambda p: int(p.stem.split("_")[3]))
    m = {"seeds": [], "m17": [], "d1": []}
    for p in parts:
        o = pickle.loads(p.read_bytes())
        for k in m:
            m[k] += o[k]
        m["m17_f"], m["d1_f"] = o["m17_f"], o["d1_f"]
    (H / f"v10_k2_{scope}.pkl").write_bytes(pickle.dumps(m))
    print(scope, len(m["seeds"]), min(m["seeds"]), max(m["seeds"]))
