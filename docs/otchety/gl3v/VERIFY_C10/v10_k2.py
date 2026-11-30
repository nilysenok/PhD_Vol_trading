"""VERIFY_C10: к2 — блочные перестановки строк признаков (блок 22 сессии внутри бумаги, seed бумаги = [seed, номер бумаги]) для цепочки HG; R перезапускается на каждой перестановке.
Запуск: V10_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore v10_k2.py <scope dev|full> <seed_from> <seed_to> -> v10_k2_<scope>_<from>_<to>.pkl
Склейка — v10_k2_merge.py."""
import pickle
import sys
import time

import numpy as np

import v10_core as C

scope, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
fr = C.frame(scope)
f_m17 = None
ser, _ = C.h1_series(fr, ["HG"])
f_m17 = C.m17_frame(fr["key"], ser["HG"])
out = {"seeds": [], "m17": [], "d1": [], "m17_f": f_m17, "d1_f": C.d1_frame(fr["key"], ser["HG"])}
t0 = time.time()
for sd in range(a, b + 1):
    Xp = C.perm_block(fr["X"], fr["tk"], sd, 22)
    s, _ = C.h1_series(fr, ["HG"], X=Xp)
    out["seeds"].append(sd)
    out["m17"].append(C.m17_frame(fr["key"], s["HG"]))
    out["d1"].append(C.d1_frame(fr["key"], s["HG"]))
    print(f"[{scope}] seed {sd} М17 {out['m17'][-1]:.6f} (F {f_m17:.6f}) {time.time() - t0:.0f} c", flush=True)
(C.HERE / f"v10_k2_{scope}_{a}_{b}.pkl").write_bytes(pickle.dumps(out))
