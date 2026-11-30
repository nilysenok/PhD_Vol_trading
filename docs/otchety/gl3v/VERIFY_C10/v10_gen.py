"""VERIFY_C10: генерация рядов своим кодом при заданном числе потоков (V10_THREADS = 1 | 2) -> v10_gen_t{T}.pkl.
Запуск: V10_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore v10_gen.py"""
import pickle
import time

import numpy as np

import v10_core as C
import v10_h22 as H

T = C.NTHREADS
t0 = time.time()
out = {"threads": T}
fr = C.frame("dev")
ser, sn = C.h1_series(fr, ["HG", "HGp", "INT", "INTn", "INTl", "INTg", "INTp", "INT+", "F1", "F1p", "F1l"])
out["dev"] = ser
out["dev_snaps"] = sn
print(f"[{T}] dev h1 готов {time.time() - t0:.0f} c", flush=True)
ff = C.frame("full")
sf, snf = C.h1_series(ff, ["HG"])
out["full"] = {"HG": sf["HG"], "B0": ff["b0"], "K": ff["lk"]}
out["full_snaps"] = snf
print(f"[{T}] full HG готов {time.time() - t0:.0f} c", flush=True)
f22 = H.frame22("dev")
out["h22"] = H.series22(f22)
print(f"[{T}] h22 готов {time.time() - t0:.0f} c", flush=True)
(C.HERE / f"v10_gen_t{T}.pkl").write_bytes(pickle.dumps(out))
print("записано", f"v10_gen_t{T}.pkl", f"{time.time() - t0:.0f} c")
