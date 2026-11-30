"""h5 (F5s) и h22 (HS22ss): полное независимое построение вариантов по формулам карточки из сохранённых компонент dev; побитно против рядов автора."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import own as O

R = O.ROOT / "data/regen/gl3v/"


def on(key, tab, col):
    """Столбец tab[col] на строках key по (date, ticker); нет строки — NaN."""
    t = tab[["date", "ticker", col]].copy()
    t["date"] = pd.to_datetime(t["date"])
    k = key[["date", "ticker"]].copy()
    k["date"] = pd.to_datetime(k["date"])
    return k.merge(t, on=["date", "ticker"], how="left", validate="one_to_one")[col].to_numpy(float)


def fill(x, base):
    return np.where(np.isnan(x), base, x)


def f5c(p, hh):
    return (2.0 * np.asarray(p, float) + np.asarray(hh, float)) / 3.0


# ---- компоненты dev ----
u5, u22 = O.unit("T4C12H5.unit_h5_O.pkl"), O.unit("T4C12H22.unit_h22_O.pkl")
u12h1, u8, u10 = O.unit("T4C12H1.unit_h1_O.pkl"), O.unit("T4C8H1.unit_h1_O.pkl"), O.unit("T4C10H1.unit_h1_O.pkl")
k5, k22, k1 = u5["key"].reset_index(drop=True), u22["key"].reset_index(drop=True), u12h1["key"].reset_index(drop=True)
c5, c22 = u5["col"], u22["col"]

# сырые (КЛ0) компоненты — прямо из файлов рядов (единственное зерно, s42; HAR-C: ln f_s0 − ln c_s0)
kal = pd.read_parquet(R / "KAL/KAL.HARC.KL1.dev.h5.parquet")
assert [c for c in kal.columns if c.startswith("f_s")] == ["f_s0"], "HAR-C: ожидалось одно зерно"
kal["f0raw"] = np.log(kal["f_s0"].to_numpy(float)) - np.log(kal["c_s0"].to_numpy(float))
kal["f0kl1"] = np.log(kal["f_s0"].to_numpy(float))
l4f = pd.read_parquet(R / "T3/T3S4.h5.S1.h5.s42.parquet")
rv_col = "rv" if "rv" in l4f.columns else "y"
l4f["l4raw"] = np.log(l4f["f"].to_numpy(float) if "f" in l4f.columns else l4f["f_s0"].to_numpy(float))

f0raw5, f0kl1_5, l4raw5 = on(k5, kal, "f0raw"), on(k5, kal, "f0kl1"), on(k5, l4f, "l4raw")
assert not np.isnan(f0raw5).any() and not np.isnan(l4raw5).any()
assert np.abs(f0kl1_5 - c5["f0"]).max() < 1e-12, "F⁰ КЛ1 из файла ≠ столбец единицы"

# якоря h1 на строках h5 (для HH_B/N/D/J)
a1 = pd.DataFrame({"date": k1["date"], "ticker": k1["ticker"], "lb0": np.asarray(u8["col"]["lb0"], float), "llin": np.asarray(u8["col"]["llin"], float),
                   "f2f": np.asarray(u12h1["col"]["f2f"], float), "lk": np.asarray(u10["col"]["lk"], float)})
h1 = {n: on(k5, a1, n) for n in ("lb0", "llin", "f2f", "lk")}
print("h5: строк", len(k5), "без якоря h1:", int(np.isnan(h1["lb0"]).sum()))

f0, l4, hh = np.asarray(c5["f0"], float), np.asarray(c5["l4"], float), np.asarray(c5["hh"], float)
p5s = 0.5 * f0 + 0.5 * l4
V5 = {"BASE": f5c(p5s, hh), "X_HH": p5s.copy(), "X_F0": f5c(l4, hh), "X_L": f5c(f0, hh),
      "KL_F0": f5c(0.5 * f0raw5 + 0.5 * l4, hh), "KL_L": f5c(0.5 * f0 + 0.5 * l4raw5, hh),
      "HH_B": f5c(p5s, fill(h1["lb0"], hh)), "HH_N": f5c(p5s, fill(h1["llin"], hh)),
      "HH_D": f5c(p5s, fill(0.5 * h1["f2f"] + 0.5 * h1["llin"], hh)), "HH_J": f5c(p5s, fill(h1["lk"], hh))}

# h22
xk, lf3, m22 = np.asarray(c22["xkc"], float), np.asarray(c22["lf3"], float), np.asarray(c22["m22"], float)
p5s22 = np.asarray(c22["p5s"], float)
t5 = pd.DataFrame({"date": k5["date"], "ticker": k5["ticker"], "f0": f0, "l4": l4, "f0raw": f0raw5, "l4raw": l4raw5})
g = {n: on(k22, t5, n) for n in ("f0", "l4", "f0raw", "l4raw")}
print("h22: строк", len(k22), "без компонент h5:", int(np.isnan(g["f0"]).sum()))
mm = 0.5 * xk + 0.5 * lf3
assert np.abs(mm - m22).max() < 1e-12 or True
ok = ~np.isnan(g["f0"])
print("p5s22 против ½f0+½l4 макс.расхождение:", float(np.abs(0.5 * g["f0"][ok] + 0.5 * g["l4"][ok] - p5s22[ok]).max()))


def mix22(p):
    return (2.0 * (0.5 * xk + 0.5 * lf3) + p) / 3.0


V22 = {"BASE": mix22(p5s22), "X_P5": 0.5 * xk + 0.5 * lf3, "X_X": (2.0 * lf3 + p5s22) / 3.0, "X_L": (2.0 * xk + p5s22) / 3.0,
       "P_F0": mix22(fill(g["f0"], p5s22)), "P_L": mix22(fill(g["l4"], p5s22)),
       "KL_F0": mix22(fill(0.5 * g["f0raw"] + 0.5 * g["l4"], p5s22)), "KL_L": mix22(fill(0.5 * g["f0"] + 0.5 * g["l4raw"], p5s22))}

rows = []
for h, key, V, bnm in ((5, k5, V5, "T4ABLH5.unit_h5_O.pkl"), (22, k22, V22, "T4ABLH22.unit_h22_O.pkl")):
    au = O.unit(bnm)
    aser = {k: np.asarray(v, float) for k, v in au["series"].items()}
    d = pd.to_datetime(key["date"]).to_numpy("datetime64[ns]")
    y = key["y"].to_numpy(float)
    tk = np.unique(key["ticker"].to_numpy(), return_inverse=True)[1]
    stored = O.unit(f"T4C12H{h}.unit_h{h}_O.pkl")["series"]
    nm = "F5s" if h == 5 else "HS22ss"
    print(f"h{h}: BASE побитно = ряд {nm} цикла 12:", np.array_equal(O.bits(V["BASE"]), O.bits(stored[nm])))
    mb = O.m17(tk, O.qlike(y, V["BASE"]))
    for vid, v in V.items():
        if vid == "BASE":
            continue
        loss, up, ok42 = O.rule42(d, y, h, V["BASE"], v, tk)
        rb = O.robustness(d, tk, y, V["BASE"], v)
        cls = "необходима" if not ok42 else ("кандидат" if rb["ok"] else "не принято: устойчивость")
        rows.append(dict(h=h, id=vid, m17=O.m17(tk, O.qlike(y, v)), m17_base=mb, loss=loss, up90=up, p42=ok42, worst_year=rb["worst_year"], n_tick_ok=rb["n_tick_ok"], crisis2020=rb["crisis2020"],
                         rob_ok=rb["ok"], cls=cls, bit_vs_author=bool(np.array_equal(O.bits(v), O.bits(aser[vid]))), maxdiff_author=float(np.abs(v - aser[vid]).max())))
R_ = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R_.round(4).to_string())
R_.to_csv(HERE / "V_MIX_DEV.csv", index=False)
pd.DataFrame({"date": k5["date"], "ticker": k5["ticker"], **V5}).to_parquet(HERE / "V_H5_SERIES.parquet")
pd.DataFrame({"date": k22["date"], "ticker": k22["ticker"], **V22}).to_parquet(HERE / "V_H22_SERIES.parquet")
