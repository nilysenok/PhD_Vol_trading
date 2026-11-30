import sys, time, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12")
import numpy as np
import c12v_core as V
C = V.C
SC = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12/"
t0 = time.time()
fr = V.frame1()
print("кадр", len(fr["key"]), "строк; l5 из full:", fr["n_fill"], "; общих строк с full:", fr["n_overlap"], "побитно:", fr["same_overlap"], "NaN l5:", int(np.isnan(fr["l5"]).sum()), "t+max", fr["key"]["tp"].max().date(), "date max", fr["key"]["date"].max().date(), flush=True)
au = V.load_unit("T4C12H1.unit_h1_O.pkl")
aser = {k: np.asarray(v, float) for k, v in au["series"].items()}
print("ряды автора:", list(aser))
l5, tk, d = fr["l5"], fr["tk"], fr["d"]
x13 = fr["x13"]
mono = V.MB_SIGN + [0]
jobs = {
    "HG": lambda: V.run_walk(fr, x13),
    "HGT": lambda: V.run_walk(fr, np.column_stack([x13, l5])),
    "HGTp": lambda: V.run_walk(fr, np.column_stack([x13, C.shifted(l5, tk, d, 252)])),
    "HGTL": lambda: V.run_walk(fr, np.column_stack([x13, V.past_mean(l5, tk, d)])),
    "HGTMb": lambda: V.run_walk(fr, np.column_stack([fr["xmb"], l5]), mono),
    "HGMb": lambda: V.run_walk(fr, fr["xmb"], V.MB_SIGN),
    "C1k": lambda: V.run_walk(fr, np.column_stack([x13, np.zeros(len(l5))])),
}
mine, snaps = {}, {}
amap = {"HG": "B0"}
for nm, f in jobs.items():
    t1 = time.time()
    mine[nm], snaps[nm] = f()
    a = aser[amap.get(nm, nm)]
    dif = np.abs(mine[nm] - a)
    print(f"{nm}: М17 {C.m17q(fr['y'], mine[nm], tk):.10f} автор {C.m17q(fr['y'], a, tk):.10f}; max|Δ lnF| {dif.max():.3e}; побитно {bool(np.array_equal(C.bits(mine[nm]), C.bits(a)))}; строк различных {(mine[nm] != a).sum()}; {time.time()-t1:.0f} с", flush=True)
    print("   точки по годам:", [(s['year'], s['point'], s['won']) for s in snaps[nm]], flush=True)
pickle.dump(dict(mine=mine, snaps=snaps, key=fr["key"], l5=l5, p5=fr["p5"], b0=fr["b0"]), open(SC + "h1_mine.pkl", "wb"))
print("готово", time.time() - t0)
