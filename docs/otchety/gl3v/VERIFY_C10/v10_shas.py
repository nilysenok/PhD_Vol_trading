"""VERIFY_C10: sha256 рядов (байты float64 ln F в порядке ключа) и файлов автора."""
import pickle

import numpy as np

import v10_core as C

G2 = pickle.loads((C.HERE / "v10_gen_t2.pkl").read_bytes())
for nm in ("HG", "INT", "F1"):
    print("dev", nm, C.arr_sha(np.asarray(G2["dev"][nm], float)))
print("full HG", C.arr_sha(np.asarray(G2["full"]["HG"], float)))
for k in ("B0", "HD22", "HD22L"):
    print("h22", k, C.arr_sha(np.nan_to_num(np.asarray(G2["h22"][k], float))))
T4 = C.T4
for f in ("T4C10H1.unit_h1_O.pkl", "T4C10H1.F.full_h1.parquet", "T4C10H1.C2k.full_h1.json", "T4C10H22.unit_h22_O.pkl"):
    print(f, C.sha_file(T4 / f))
for f in ("C10_DEV.md", "C10_R1.csv", "C10_MECH.csv", "C10_YEARS.csv", "C10_TICK.csv", "C10_FULL.md", "C10_FULL.csv", "C10_FULL_STATS.csv", "C10_FULL_YEARS.csv"):
    print(f, C.sha_file(C.OT / "T4/C10" / f))
