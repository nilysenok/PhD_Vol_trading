"""G2: кадр dev h22 воспроизводит базы C9 (VERIFY_C9: HS22 0,495766, M22 0,510897); печать NaN по столбцам."""
import sys

import numpy as np
import v0_common as V

f = V.frame()
y = f["y"].to_numpy()
print("строк:", len(f), "дат:", f["date"].nunique(), "max date:", f["date"].max().date(), "max tp:", f["tp"].max().date())
print("NaN по столбцам:", {c: int(f[c].isna().sum()) for c in f.columns if f[c].dtype.kind == "f"})
for c in ("lk", "lk1", "j1b", "M22", "HS22", "P5", "H1", "c5", "c1", "gru", "gru_raw", "lstm"):
    ok = np.isfinite(f[c].to_numpy())
    print(f"{c:8s} М17 (строки с рядом {ok.sum()}): {V.m17(f, V.qlike(y, f[c].to_numpy()), ok):.6f}")
hs = V.m17(f, V.qlike(y, f["HS22"].to_numpy()))
m22 = V.m17(f, V.qlike(y, f["M22"].to_numpy()))
assert len(f) == 21097, len(f)
assert abs(hs - 0.495766) < 1e-6 and abs(m22 - 0.510897) < 1e-6, (hs, m22)
print("OK v0: строк 21097, HS22", round(hs, 6), "M22", round(m22, 6))
sys.exit(0)
