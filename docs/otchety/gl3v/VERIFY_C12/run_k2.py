import sys, time, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12")
import numpy as np
import c12v_core as V
C = V.C
SC = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12/"
fr = V.frame1()
au = V.load_unit("T4C12H1.unit_h1_O.pkl")
c2 = au["c2"]
print("ключи c2 автора:", list(c2))
tk, d, l5, x13 = fr["tk"], fr["d"], fr["l5"], fr["x13"]
mine = pickle.load(open(SC + "h1_mine.pkl", "rb"))
mhgt = C.m17q(fr["y"], mine["mine"]["HGT"], tk)
res = []
for s in range(1, 100):
    lp = V.C9.perm_block(l5, tk, s)
    f, _ = V.run_walk(fr, np.column_stack([x13, lp]))
    res.append(C.m17q(fr["y"], f, tk))
res = np.array(res)
a = np.asarray(c2["m17_perm"], float)
print("первые 19: max|Δ М17 перест| к автору", np.abs(res[:19] - a).max())
print("М17 HGT", mhgt, "; перестановки min/mean/max", res.min(), res.mean(), res.max())
for n in (19, 99):
    k = int((res[:n] <= mhgt).sum())
    print(f"n={n}: не хуже HGT {k}; p = {(1 + k) / (n + 1):.4f}")
print("p автора", c2["p"], "блок", c2.get("block"), "seeds", c2.get("seeds")[:3], "...")
pickle.dump(res, open(SC + "k2_mine.pkl", "wb"))
