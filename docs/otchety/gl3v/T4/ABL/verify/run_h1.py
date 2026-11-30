import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import own as O

H = O.H1()
auth = O.unit("T4ABLH1.unit_h1_O.pkl")
aser = {k: np.asarray(v, float) for k, v in auth["series"].items()}
assert (auth["key"]["date"].to_numpy() == H.key["date"].to_numpy()).all()

specs = {"BASE": dict(), "T0": dict(trees=False), "L0": dict(ell5=False)}
for g, cols in O.GROUPS.items():
    specs[g] = dict(drop=tuple(cols))
for c in O.HG:
    specs["F_" + c] = dict(drop=(c,))
for k, a in (("A_B", "B"), ("A_N", "N"), ("A_L", "L"), ("A_J", "J")):
    specs[k] = dict(anchor=a)

ser, times = {}, {}
for vid, kw in specs.items():
    t0 = time.perf_counter()
    ser[vid] = H.run(**kw)
    times[vid] = time.perf_counter() - t0
    print(vid, round(times[vid], 1), flush=True)

# вложения (известный ответ): BASE = HGT, T0 = HH½, L0 = HGr цикла 12 — побитно
emb = {"BASE": "HGT", "T0": "HH½", "L0": "HGr"}
for v, nm in emb.items():
    print("embed", v, nm, "bitwise", np.array_equal(O.bits(ser[v]), O.bits(H.ser12[nm])), "maxdiff", float(np.abs(ser[v] - H.ser12[nm]).max()))

rows = []
yv, tk, d = H.y, H.tk, H.d
mb = O.m17(tk, O.qlike(yv, ser["BASE"]))
for vid in specs:
    if vid == "BASE":
        continue
    loss, up, ok42 = O.rule42(d, yv, 1, ser["BASE"], ser[vid], tk)
    rb = O.robustness(d, tk, yv, ser["BASE"], ser[vid])
    mv = O.m17(tk, O.qlike(yv, ser[vid]))
    cls = "необходима" if not ok42 else ("кандидат" if rb["ok"] else "не принято: устойчивость")
    rows.append(dict(id=vid, m17=mv, m17_base=mb, loss=loss, up90=up, p42=ok42, worst_year=rb["worst_year"], n_tick_ok=rb["n_tick_ok"], crisis2020=rb["crisis2020"], rob_ok=rb["ok"], cls=cls,
                     bit_vs_author=bool(np.array_equal(O.bits(ser[vid]), O.bits(aser[vid]))), maxdiff_author=float(np.abs(ser[vid] - aser[vid]).max()), sec=times[vid]))
R = pd.DataFrame(rows)

# JOINT: признаки, чьё одиночное выключение дало «кандидат» — по МОИМ результатам
joint = tuple(r.id[2:] for r in R.itertuples() if r.id.startswith("F_") and r.cls == "кандидат")
print("JOINT состав (мой):", joint)
ser["JOINT"] = H.run(drop=joint)
loss, up, ok42 = O.rule42(d, yv, 1, ser["BASE"], ser["JOINT"], tk)
rb = O.robustness(d, tk, yv, ser["BASE"], ser["JOINT"])
cls = "необходима" if not ok42 else ("кандидат" if rb["ok"] else "не принято: устойчивость")
R = pd.concat([R, pd.DataFrame([dict(id="JOINT", m17=O.m17(tk, O.qlike(yv, ser["JOINT"])), m17_base=mb, loss=loss, up90=up, p42=ok42, worst_year=rb["worst_year"], n_tick_ok=rb["n_tick_ok"],
                                      crisis2020=rb["crisis2020"], rob_ok=rb["ok"], cls=cls, bit_vs_author=bool(np.array_equal(O.bits(ser["JOINT"]), O.bits(aser["JOINT"]))),
                                      maxdiff_author=float(np.abs(ser["JOINT"] - aser["JOINT"]).max()), sec=0.0)])], ignore_index=True)
pd.set_option("display.width", 250)
print(R.round(4).to_string())
R.to_csv(__import__("pathlib").Path(__file__).parent / "V_H1_DEV.csv", index=False)
out = pd.DataFrame({"date": H.key["date"], "ticker": H.key["ticker"], **{k: v for k, v in ser.items()}})
out.to_parquet(__import__("pathlib").Path(__file__).parent / "V_H1_SERIES.parquet")
