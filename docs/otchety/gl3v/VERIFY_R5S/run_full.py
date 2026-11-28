"""Р5-VERS: М17 full принятых (2017–2025, КЛ — по моему выбору на dev) и М17 full без HYDR. Цель янв–фев 2026 входит в М17 full по (60)."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5S")
import vlib as V  # noqa: E402
import vrun as R  # noqa: E402

AUTH = {  # из S2_FULL.md авторов: (М17 full, без HYDR или None)
    ("h1", "T1S2.R1"): (0.3744, None), ("h1", "T1-FULL-FINAL"): (0.3737, None), ("h1", "T1S.S1"): (0.3733, None),
    ("h5", "T2U.Kv.r2"): (0.6321, 0.6441), ("h5", "T2S2.F7"): (0.6316, 0.6435), ("h5", "T2S2.D4"): (0.6269, 0.6385),
    ("h5", "T2S2.D3"): (0.6257, 0.6372), ("h5", "T2S2.D2"): (0.6242, 0.6356), ("h5", "T2S2.D1"): (0.6239, 0.6352),
    ("h5", "T2S2.T80"): (0.6367, 0.6488), ("h5", "T2S2.G100"): (0.6341, 0.6462),
    ("h22", "T2U.Kv"): (1.0750, 1.1028), ("h22", "T2S2.F7"): (1.0717, 1.0991), ("h22", "T2S2.F4"): (1.0500, 1.0759),
    ("h22", "T2S2.F3"): (1.0420, 1.0673), ("h22", "T2S2.F1"): (1.0489, 1.0748), ("h22", "T2S2.D6"): (1.0624, 1.0894),
    ("h22", "T2S2.R2"): (1.0871, 1.1152), ("h22", "T2S2.K3"): (1.0494, 1.0752),
    ("h5", "US.L4"): (0.6328, None), ("h5", "T3S2.H1"): (0.6326, None), ("h5", "T3S2.R2"): (0.6357, None)}


def full_m17(frames, h):
    L = V.pair(frames, frames, h, "full")
    return V.m17(L, "a"), V.m17(L, "a", drop=("HYDR",)), len(L)


def main():
    rows = []
    # --- HAR-J h1: R1 (только откалиброванный полный ряд автора; сырой f = f / c) ---
    full = pd.read_parquet(V.RG + "T1/T1s2.R1.KL1.full.h1.parquet")
    raw = full.assign(f=full["f"] / full["c"])
    fr = V.frame(raw, 1)
    mine_c = V.factor(fr, "KL1")
    ref = fr.merge(full[["date", "ticker", "c"]], on=["date", "ticker"])
    print("T1S2.R1 h1: max|c_мой − c_автора| =", float(np.abs(V.factor(fr, "KL1") - ref["c"].to_numpy()).max()), "строк", len(fr))
    dev = V.frame(pd.read_parquet(V.RG + "T1/T1s2.R1.KL0.dev.h1.parquet"), 1)
    j = dev.merge(fr, on=["date", "ticker"], suffixes=("", "_f"))
    print("сырой dev = f/c полного ряда на dev-строках: max отн. разность", float((j["f"] / j["f_f"] - 1).abs().max()), "строк", len(j))
    cal = V.calibrated(fr, "KL1")
    ex = V.frame(pd.read_parquet(V.RG + "T1/T1-FULL-FINAL_h1.parquet"), 1, rv="y", f="f")
    s1 = pd.read_parquet(V.RG + "T1/T1s.S1.KL1.full.h1.parquet")
    for name, frs in (("T1S2.R1", [cal]), ("T1-FULL-FINAL", [V.calibrated(ex, "KL1")]), ("T1S.S1", [V.frame(s1, 1)])):
        a, nh, n = full_m17(frs, 1)
        rows.append({"h": "h1", "id": name, "m17_full": a, "m17_noHYDR": nh, "n": n})
    # --- XGBoost: КЛ — мои выборы на dev из out_t2.csv ---
    t2 = pd.read_csv(R.OUT + "out_t2.csv")
    t2 = t2[~t2["id"].str.contains("против")]
    for h, base_path, base_kl in ((5, "U/T2U.Kv.r2_h5_s{s}.parquet", "KL1"), (22, "U/T2U.Kv_h22_s{s}.parquet", "KL0")):
        specs = [("T2U.Kv.r2" if h == 5 else "T2U.Kv", base_path, base_kl)]
        for c in t2[t2["h"] == h]["id"]:
            kl = t2[(t2["h"] == h) & (t2["id"] == c)]["kl"].iloc[0]
            specs.append((c, f"U/T2S2/{c.split('.')[1]}_h{h}_s{{s}}.parquet", kl))
        for name, p, kl in specs:
            if (f"h{h}", name) not in AUTH:
                continue
            raw = R.seeds_frames([p.format(s=s) for s in (42, 43, 44)], h, "y", "F")
            a, nh, n = full_m17([V.calibrated(d, kl) for d in raw], h)
            rows.append({"h": f"h{h}", "id": name, "kl": kl, "m17_full": a, "m17_noHYDR": nh, "n": n})
    # --- LightGBM h5: dev + full-часть, КЛ1 ---
    def seed(p_dev, p_full, s):
        d = pd.read_parquet(V.RG + p_dev.format(s=s))
        return V.frame(pd.concat([d, pd.read_parquet(V.RG + p_full.format(s=s))]) if p_full else d, 5)
    for name, pd_, pf in (("US.L4", "U/Us.L4.h5.s{s}.parquet", None), ("T3S2.H1", "T3/T3S2.H1.h5.s{s}.parquet", "T3/T3S2.H1.full.h5.s{s}.parquet"),
                          ("T3S2.R2", "T3/T3S2.R2.h5.s{s}.parquet", "T3/T3S2.R2.full.h5.s{s}.parquet")):
        a, nh, n = full_m17([V.calibrated(seed(pd_, pf, s), "KL1") for s in (42, 43, 44)], 5)
        rows.append({"h": "h5", "id": name, "kl": "KL1", "m17_full": a, "m17_noHYDR": nh, "n": n})
    t = pd.DataFrame(rows)
    t["author"] = [AUTH.get((r.h, r.id), (np.nan, None))[0] for r in t.itertuples()]
    t["author_noHYDR"] = [AUTH.get((r.h, r.id), (np.nan, np.nan))[1] for r in t.itertuples()]
    t["d_full"] = (t["m17_full"] - t["author"]).abs()
    t.to_csv(R.OUT + "out_full.csv", index=False)
    print(t.round(4).to_string())
    print("max|Δ М17 full| =", float(t["d_full"].max()))


if __name__ == "__main__":
    main()
