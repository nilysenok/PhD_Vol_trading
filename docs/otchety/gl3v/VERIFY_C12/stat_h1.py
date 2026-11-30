import sys, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12")
import numpy as np, pandas as pd
import c12v_core as V
import stat_lib as S
C, RL = V.C, V.RL
SC = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12/"
ROOT = V.ROOT
M = pickle.load(open(SC + "h1_mine.pkl", "rb"))
ser, key = dict(M["mine"]), M["key"]
fr = V.frame1()
ser["B0"] = ser["HG"]
ser["HH"] = fr["b0"]
ser["F2f"] = fr["lk"] + fr["X"][:, fr["cols"].index("ellL")]
au = V.load_unit("T4C12H1.unit_h1_O.pkl")
print("F2f, HH½ vs автор: ", np.abs(ser["F2f"] - au["series"]["F2f"]).max(), np.abs(ser["HH"] - au["series"]["HH½"]).max())
print("C1k побитно = HG:", bool(np.array_equal(C.bits(ser["C1k"]), C.bits(ser["HG"]))))
r = RL.r1(key, 1, ser["B0"], ser["HGT"], {"HGTp": ser["HGTp"], "HGTL": ser["HGTL"]})
print("R1 HGT к HG:", {k: v for k, v in r.items() if k != "ctl"})
print("контроли:", r["ctl"])
a = pd.read_csv(ROOT / "docs/otchety/gl3v/T4/C12/C12_R1.csv").iloc[0]
print("автор: adv", a.adv_pct, "yb", a.years_better, "worst", a.year_worst_pct, "tick", a.tickers_better, "p", a.p_dm, "se", a.se_pct, "mde", a.mde_pct, "holm", a.p_holm_N)
print("мой Холм m=13 (1 тест, ранг 1) =", min(1, r["p_dm"] * 13))
# механизм
mech = pd.read_csv(ROOT / "docs/otchety/gl3v/T4/C12/C12_MECH.csv")
mech = mech[mech.h == 1]
for _, m in mech.iterrows():
    x = RL.dm_full(key, ser[{"HH½": "HH"}.get(m.base, m.base)], ser[m.alt], 1)
    mb, ma = C.m17_frame(key, ser[{"HH½": "HH"}.get(m.base, m.base)]), C.m17_frame(key, ser[m.alt])
    print(f"MECH {m.alt}|{m.base}: adv {100*(1-ma/mb):.6f} (автор {m.adv_pct:.6f}); p {x['p']:.6e} ({m.p_dm:.6e}); se {x['se_pct']:.6f} ({m.se_pct:.6f}); T {x['T']} ({m['T']})")
# годы и бумаги
yrs = pd.read_csv(ROOT / "docs/otchety/gl3v/T4/C12/C12_YEARS.csv")
yy = yrs[yrs.h == 1].set_index("year")
my0, my1 = C.m17_years(key, ser["B0"]), C.m17_years(key, ser["HGT"])
print("годы: max|Δ| B0", float(np.abs(my0.to_numpy() - yy.B0.to_numpy()).max()), "F", float(np.abs(my1.to_numpy() - yy.F.to_numpy()).max()))
tk = pd.read_csv(ROOT / "docs/otchety/gl3v/T4/C12/C12_TICK.csv")
tk = tk[tk.h == 1].set_index("ticker")
t0, t1 = C.per_ticker(key, ser["B0"]), C.per_ticker(key, ser["HGT"])
print("бумаги: max|Δ| B0", float(np.abs(t0.loc[tk.index].to_numpy() - tk.B0.to_numpy()).max()), "F", float(np.abs(t1.loc[tk.index].to_numpy() - tk.F.to_numpy()).max()))
# (42)
s = pd.read_csv(ROOT / "docs/otchety/gl3v/T4/C12/C12_SIMP.csv")
for sim, ex, name in (("HGTMb", "HGT", "HGTMb к HGT"), ("HGMb", "B0", "HGMb к B0")):
    loss = 100 * (C.m17_frame(key, ser[sim]) / C.m17_frame(key, ser[ex]) - 1)
    row = s[(s.h == 1) & (s.simple == sim)].iloc[0]
    res = []
    for sd in (0, 1, 2, 3, 4):
        u90, u95 = S.boot_m17(key, 1, ser[sim], ser[ex], seed=sd)
        p95, p90 = S.boot_pool(key, 1, ser[sim], ser[ex], seed=sd)
        res.append((u90, u95, p95, p90))
    res = np.array(res)
    print(f"(42) {name}: потеря {loss:.4f} % (автор {row.loss_pct:.4f}); авт. upper90 {row.upper90_pct:.4f}, ref {row.upper90_ref:.4f}, pass {row.pass_}" if hasattr(row, "pass_") else f"(42) {name}: потеря {loss:.4f} (автор {row.loss_pct:.4f}); авт. upper90 {row.upper90_pct:.4f}, ref {row.upper90_ref:.4f}, pass {row['pass']}")
    print("   мои по 5 seed: M17 совм. 90 %% [%.3f..%.3f]; M17 совм. 95 %% [%.3f..%.3f]; пул 95-й [%.3f..%.3f] (автор seed 0: пул 95-й); пул 90-й [%.3f..%.3f]" % (res[:, 0].min(), res[:, 0].max(), res[:, 1].min(), res[:, 1].max(), res[:, 2].min(), res[:, 2].max(), res[:, 3].min(), res[:, 3].max()))
    print("   seed0 пул 95:", res[0, 2], " seed0 M17 90:", res[0, 0])
    print("   решение по карточке (потеря<=0.5 и совм.90<=1.0):", loss <= 0.5 and res[:, 0].max() <= 1.0, "; по автору:", bool(row["pass"]))
