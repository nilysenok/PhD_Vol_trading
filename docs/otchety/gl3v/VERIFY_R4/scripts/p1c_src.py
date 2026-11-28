"""Р4-V п.1: ряды H, X, L в parquet ≟ независимое чтение исходных файлов (ключи, rv, прогнозы)."""
import numpy as np, pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
d = pd.read_parquet(R + "data/regen/gl3v/T4/T4C3H1.full_h1_O.parquet")
CUT = pd.Timestamp("2025-12-31")
src = {"H": "data/regen/gl3v/KAL/KAL.HARU.KL1.full.h1.parquet", "X": "data/regen/gl3v/KAL/KAL.XGBH.KL1.full.h1.parquet",
       "L": "data/regen/gl3v/T3/T3c5.F2f.full.h1.s0.parquet"}
dk = d.set_index(["date", "ticker"])
for k, p in src.items():
    s = pd.read_parquet(R + p)
    s["date"] = pd.to_datetime(s["date"])
    if "tp" in s:
        s["tp"] = pd.to_datetime(s["tp"])
    s = s[(s.date <= CUT) & (s.date >= "2017-01-01")]
    if "tp" in s:
        s = s[s.tp <= CUT]
    s = s.set_index(["date", "ticker"])
    inter = dk.index.intersection(s.index)
    print(k, "строк источника в окне", len(s), "ключей в parquet", len(dk), "общих", len(inter),
          "ключей parquet вне источника", len(dk.index.difference(s.index)))
    cols = {"H": ["f_s0", "c_s0"], "X": None, "L": ["f"]}[k]
    if k == "X":
        lnf = np.mean([np.log(s[f"c_s{i}"]) for i in range(3)], axis=0)
        cand = {"exp(mean ln c_s)": pd.Series(np.exp(lnf), s.index)}
        lnf2 = np.mean([np.log(s[f"f_s{i}"]) for i in range(3)], axis=0)
        cand["exp(mean ln f_s)"] = pd.Series(np.exp(lnf2), s.index)
    else:
        cand = {c: s[c] for c in cols}
    for n, v in cand.items():
        a = v.loc[inter].to_numpy(); b = dk.loc[inter, "f_" + k].to_numpy()
        print("   ", n, "max |rel diff| с f_" + k, float(np.max(np.abs(a / b - 1))))
    a = s.loc[inter, "rv"].to_numpy(); b = dk.loc[inter, "rv"].to_numpy()
    print("    rv: max |rel diff|", float(np.max(np.abs(a / b - 1))))
    if "tp" in s:
        print("    tp равен:", bool((s.loc[inter, "tp"].values == dk.loc[inter, "tp"].values).all()))
# rv одинаков во всех источниках и >0
print("rv>0:", bool((d.rv > 0).all()))
