import sys, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12")
import numpy as np, pandas as pd
import c12v_core as V
import stat_lib as S
C, RL, C9 = V.C, V.RL, V.C9
SC = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12/"
R = V.ROOT / "docs/otchety/gl3v/T4/C12/"
M = pickle.load(open(SC + "h5_22_mine.pkl", "rb"))
simp = pd.read_csv(R / "C12_SIMP.csv")
mech = pd.read_csv(R / "C12_MECH.csv")
reest = pd.read_csv(V.ROOT / "docs/otchety/gl3v/REESTR.csv", dtype=str)


def one(h, key, sim_name, sim, ex_name, ex):
    loss = 100 * (C9.m17_frame(key, sim) / C9.m17_frame(key, ex) - 1)
    row = simp[(simp.h == h) & (simp.simple == sim_name)].iloc[0]
    res = np.array([S.boot_m17(key, h, sim, ex, seed=s) + S.boot_pool(key, h, sim, ex, seed=s) for s in range(5)])
    print(f"(42) h{h} {sim_name} к {ex_name}: потеря {loss:.5f} (автор {row.loss_pct:.5f}); автор upper90 {row.upper90_pct:.5f}, ref {row.upper90_ref:.5f}, pass {row['pass']}")
    print("   мои: M17-совм. 90%% [%.4f..%.4f]; M17-совм. 95%% [%.4f..%.4f]; пул 95-й [%.4f..%.4f] (seed0 %.9f); пул 90-й [%.4f..%.4f]" % (res[:, 0].min(), res[:, 0].max(), res[:, 1].min(), res[:, 1].max(), res[:, 2].min(), res[:, 2].max(), res[0, 2], res[:, 3].min(), res[:, 3].max()))
    print("   решение по карточке:", bool(loss <= 0.5 and res[:, 0].max() <= 1.0), "; по автору:", bool(row["pass"]), "; ПО ВСЕМ моим вариантам границ:", bool(loss <= 0.5 and res.max() <= 1.0))
    # механизм и DM
    mrow = mech[(mech.h == h) & (mech.alt == sim_name)]
    x = RL.dm_full(key, ex, sim, h)
    mb, ma = C9.m17_frame(key, ex), C9.m17_frame(key, sim)
    if len(mrow):
        m = mrow.iloc[0]
        print(f"   DM: adv {100*(1-ma/mb):.6f} ({m.adv_pct:.6f}); p {x['p']:.6e} ({m.p_dm:.6e}); se {x['se_pct']:.6f} ({m.se_pct:.6f}); T {x['T']} ({m['T']})")


k5, k22 = M["k5"], M["k22"]
one(5, k5, "F5s", M["F5s"], "B0", M["B0_5"])
one(22, k22, "HS22s", M["HS22s"], "B0", M["B0_22"])
one(22, k22, "HS22ss", M["HS22ss"], "HS22s(точная)", M["HS22s"])
# D1 и реестр
for h, key, nm, f in ((5, k5, "B0", M["B0_5"]), (5, k5, "F5s", M["F5s"]), (22, k22, "B0", M["B0_22"]), (22, k22, "HS22s", M["HS22s"]), (22, k22, "HS22ss", M["HS22ss"])):
    r = reest[(reest.id == f"T4C12H{h}.{nm}") & (reest.kind == "res") & (reest.scope == "dev")]
    print(f"D1 h{h} {nm}: мой {C9.d1_frame(key, f):.12f} реестр {r.iloc[0].qlike_dev if len(r) else None}")
# годы, бумаги
yrs = pd.read_csv(R / "C12_YEARS.csv")
for h, key, B0, F in ((5, k5, M["B0_5"], M["B0_5"]), (22, k22, M["B0_22"], M["HS22s"])):
    yy = yrs[yrs.h == h].set_index("year")
    print(f"годы h{h} (F = точная): max|Δ| B0 {np.abs(C9.m17_years(key, B0).to_numpy() - yy.B0.to_numpy()).max():.2e} F {np.abs(C9.m17_years(key, F).to_numpy() - yy.F.to_numpy()).max():.2e}")
# R1-подобные факты для HS22s против HS22 (карточка: (42), не R1). Бумаги лучше / годы
for nm, f in (("HS22s", M["HS22s"]), ("HS22ss", M["HS22ss"])):
    ya, yb = C9.m17_years(k22, f), C9.m17_years(k22, M["B0_22"])
    print(nm, "к HS22: лет лучше", int((ya < yb).sum()), "худший год %", float(100 * (ya / yb - 1).max()), "бумаг лучше", int((C9.per_ticker(k22, f) < C9.per_ticker(k22, M["B0_22"])).sum()))
