"""C13 a0: сверка кадров с FIX (М17 dev/full известных рядов) и М17 всех рядов по окнам dev / W22 / full. Только stdout."""
from __future__ import annotations

import c13_common as K

for h, cols in ((5, ["F5c", "P5", "F0", "HARC", "HARCraw", "L", "HHd", "HGd", "GRU", "LSTM"]),
                (22, ["HS22", "M22", "P5d", "F5cd", "HARC5d", "X", "L", "HARC22", "GRU", "GRUraw", "LSTM"])):
    k = K.frame(h)
    W = K.windows(k)
    y = k["y"].to_numpy(float)
    print(f"h{h}: строк {len(k)}, dev {W['dev'].sum()}, W22 {W['W22'].sum()}, full {W['full'].sum()}, t⁺ max {k['tp'].max().date()}")
    if h == 5:
        print("  max|F0 − HARC| (C8 lf0 против KAL HARC КЛ1):", float((k["F0"] - k["HARC"]).abs().max()))
    for c in cols:
        L = K.qlike(y, k[c].to_numpy(float))
        print(f"  {c:8s} " + "  ".join(f"{w} {K.m17(k, L, W[w]):.5f}" for w in ("dev", "W22", "full")))
