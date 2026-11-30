import sys, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12")
import numpy as np, pandas as pd
import c12v_core as V
C, RL, C9 = V.C, V.RL, V.C9
C8 = C9.C8
SC = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12/"


def key_of(name):
    u = V.load_unit(name)
    return C9.key_of(u), np.asarray(u["series"]["F"], float), u


def on(key, df, col):
    m = key[["date", "ticker"]].merge(df[["date", "ticker", col]], on=["date", "ticker"], how="left", validate="one_to_one")
    return m[col].to_numpy(float)


def d1(key, f):
    return C9.d1_frame(key, f)


def same(a, b):
    return float(np.nanmax(np.abs(a - b))), bool(np.array_equal(C9.bits(a), C9.bits(b)))


# ---------------- h5 ----------------
k5, f5c_c9, _ = key_of("T4C9H5.unit_h5_O.pkl")
ku8, p5_8, _ = key_of("T4C8H5.unit_h5_O.pkl")
print("h5: ключ C9 = ключ C8:", len(k5) == len(ku8) and (k5.date.to_numpy() == ku8.date.to_numpy()).all() and (k5.ticker.to_numpy() == ku8.ticker.to_numpy()).all(), "строк", len(k5), "tp max", k5.tp.max().date(), "date max", k5.date.max().date())
k1_, hh_u, _ = key_of("T4C8H1.unit_h1_O.pkl")
hh = on(k5, k1_.assign(v=hh_u), "v")
print("HH½(d) на ключе h5: NaN", int(np.isnan(hh).sum()))
f0 = C8.kal_lnf("KAL/KAL.HARC.KL1.dev.h5.parquet")
l4 = C8.raw_lnf([["T3/T3S4.h5.S1.h5.s42.parquet"]], 5, kl=True)
r2 = C8.raw_lnf([[f"T3/T3S2.R2.h5.s{s}.parquet"] for s in (42, 43, 44)], 5, kl=True)
F0, L4, R2 = on(k5, f0, "lnf"), on(k5, l4, "lnf"), on(k5, r2, "lnf")
print("NaN F0/L4/R2:", int(np.isnan(F0).sum()), int(np.isnan(L4).sum()), int(np.isnan(R2).sum()))
P5 = on(k5, pd.DataFrame({"date": ku8.date, "ticker": ku8.ticker, "v": p5_8}), "v")
print("P5½ C8 vs ½(F⁰+L[R2]) (мой пересчёт КЛ1 и ряда):", same(P5, 0.5 * (F0 + R2)))
B0_5 = (2 * P5 + hh) / 3
print("F5c C9 vs (2P5½+HH½)/3:", same(B0_5, f5c_c9))
F5s = (2 * (0.5 * F0 + 0.5 * L4) + hh) / 3
F5r = (2 * (0.5 * F0 + 0.5 * R2) + hh) / 3
au5 = V.load_unit("T4C12H5.unit_h5_O.pkl")
print("F5s мой vs автор:", same(F5s, np.asarray(au5["series"]["F5s"], float)), "; F5r (L=R2) vs F5c:", same(F5r, f5c_c9))
print("М17 dev: B0 %.8f F5s %.8f; D1 B0 %.8f F5s %.8f" % (C9.m17_frame(k5, f5c_c9), C9.m17_frame(k5, F5s), d1(k5, f5c_c9), d1(k5, F5s)))

# ---------------- h22 ----------------
k22, b0_22, au22 = key_of("T4C9H22.unit_h22_O.pkl")
print("h22: строк", len(k22), "tp max", k22.tp.max().date())
x3 = C8.raw_lnf([[f"U/T2S2/K3_h22_s{s}.parquet"] for s in (42, 43, 44)], 22, kl=False)
l3 = C8.raw_lnf([["T3/T3c3.F3.full.h22.s0.parquet"]], 22, kl=False)
xc = C8.raw_lnf([["U/T2S4/Kc_h22_s42.parquet"]], 22, kl=False)
X3, L3, XC = on(k22, x3, "lnf"), on(k22, l3, "lnf"), on(k22, xc, "lnf")
print("NaN X3/L3/XC:", int(np.isnan(X3).sum()), int(np.isnan(L3).sum()), int(np.isnan(XC).sum()))
P5_22 = on(k22, pd.DataFrame({"date": ku8.date, "ticker": ku8.ticker, "v": p5_8}), "v")
print("P5½(d) на ключе h22: NaN", int(np.isnan(P5_22).sum()))
M22 = 0.5 * X3 + 0.5 * L3
print("B0 h22 (2M22+P5)/3 vs C9:", same((2 * M22 + P5_22) / 3, b0_22))
p5s_tab = pd.DataFrame({"date": k5.date, "ticker": k5.ticker, "v": 0.5 * F0 + 0.5 * L4})
P5S = on(k22, p5s_tab, "v")
print("P5½s(d) на ключе h22: NaN", int(np.isnan(P5S).sum()))
HS22s = (2 * (0.5 * XC + 0.5 * L3) + P5_22) / 3
HS22ss = (2 * (0.5 * XC + 0.5 * L3) + P5S) / 3
for nm, v in (("HS22s", HS22s), ("HS22ss", HS22ss)):
    print(nm, "мой vs автор:", same(v, np.asarray(au22["series"][nm] if nm in au22["series"] else au22["series"], float)) if False else same(v, np.asarray(V.load_unit("T4C12H22.unit_h22_O.pkl")["series"][nm], float)))
print("М17 dev: B0 %.8f HS22s %.8f HS22ss %.8f" % tuple(C9.m17_frame(k22, x) for x in (b0_22, HS22s, HS22ss)))
pickle.dump(dict(k5=k5, B0_5=f5c_c9, F5s=F5s, k22=k22, B0_22=b0_22, HS22s=HS22s, HS22ss=HS22ss, P5S=P5S, P5=P5_22, F0=F0, L4=L4, hh=hh), open(SC + "h5_22_mine.pkl", "wb"))
