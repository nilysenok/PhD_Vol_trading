"""VERIFY_C9: полные sha256 рядов (байты float64 ln F в порядке (date, ticker), представление проверяющего) для раздела «CSV-строки»."""
import pickle

import numpy as np

import v9_core as C

R = pickle.load(open(C.HERE / "v9_result.pkl", "rb"))["RES"]
for k, v in sorted(R.items()):
    if k.startswith("g3_") and isinstance(v, tuple):
        print(k, "побитно-расхождений", v[0], "sha", v[1])
    if k.startswith("g5_"):
        print(k, v)
for h, f in ((1, "T4C9H1.unit_h1_O.pkl"), (5, "T4C9H5.unit_h5_O.pkl"), (22, "T4C9H22.unit_h22_O.pkl"), (5, "T4C9H5.F.full_h5.parquet"), (22, "T4C9H22.F.full_h22.parquet"),
              (5, "T4C9H5.C2k.full_h5.json"), (22, "T4C9H22.C2k.full_h22.json")):
    print("файл", f, C.sha_file(C.T4 / f))
k5, b5, u5 = C.c8_unit(5)
st = C.pit_state(k5, C.codes(k5["ticker"]), k5["date"].to_numpy("datetime64[ns]"))
print("F5cs/F5csp sha: см. run_log (ряды совпали побитно с автором); sha автора F5cs", C.arr_sha(np.asarray(C.load_unit(C.T4 / "T4C9H5.unit_h5_O.pkl")["series"]["F5cs"], float)))
