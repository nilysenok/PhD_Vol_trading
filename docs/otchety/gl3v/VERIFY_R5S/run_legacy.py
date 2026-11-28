"""Р5-VERS, (90): результаты в реестре T1-S2 (включая прежние sha кода 221dc9…, 97c50f…) против моего пересчёта М17 dev из рядов."""
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5S")
import vlib as V  # noqa: E402
import vrun as R  # noqa: E402

LEGACY = ("221dc9", "97c50f")


def mine(cand: str, kl: str, h: int) -> float:
    raw = V.frame(pd.read_parquet(V.RG + f"T1/T1s2.{cand}.KL0.dev.h{h}.parquet"), h)
    fr = [V.calibrated(raw, kl)]
    return V.m17(V.pair(fr, fr, h, "dev"), "a")


def main():
    r = pd.read_csv(V.ROOT + "docs/otchety/gl3v/REESTR.csv", dtype=str)
    s = r[r["id"].str.startswith("T1-S2") & (r["kind"] == "res") & (r["scope"] == "dev")].copy()
    s["sha"] = s["code_sha"].str[:6]
    out = []
    for x in s.itertuples():
        m = re.match(r"T1-S2-(\w+)\.(KL\w+)$", x.id)
        cand, kl = m.group(1), m.group(2)
        v = mine(cand, kl, int(x.h))
        out.append({"id": x.id, "h": int(x.h), "sha": x.sha, "legacy": x.sha in LEGACY, "registry": float(x.qlike_dev), "mine": v,
                    "abs_diff": abs(v - float(x.qlike_dev))})
    t = pd.DataFrame(out)
    t.to_csv(R.OUT + "out_legacy.csv", index=False)
    print(t.round(6).to_string())
    print("строк res dev:", len(t), "из них прежние sha:", int(t["legacy"].sum()), "max|Δ| по прежним:", t[t["legacy"]]["abs_diff"].max(),
          "по текущему:", t[~t["legacy"]]["abs_diff"].max())
    # полный ряд: T1-S2-FR1
    f = r[(r["id"] == "T1-S2-FR1") & (r["kind"] == "res")]
    full = pd.read_parquet(V.RG + "T1/T1s2.R1.KL1.full.h1.parquet")
    fr = [V.calibrated(V.frame(full.assign(f=full["f"] / full["c"]), 1), "KL1")]
    mf = V.m17(V.pair(fr, fr, 1, "full"), "a")
    print("T1-S2-FR1: реестр", float(f["qlike_dev"].iloc[0]), "мой", mf, "Δ", abs(mf - float(f["qlike_dev"].iloc[0])))
    z = r[r["id"].str.startswith("T1-S2-Z")]
    print("пары Z.P1R1F1 в реестре:", len(z), "из них res:", int((z["kind"] == "res").sum()))
    import glob
    print("файлы рядов Z:", glob.glob(V.RG + "T1/T1s2.Z*"))
    print("реестр: reg с прежним sha, у которых нет res:", sorted(set(r[(r["kind"] == "reg") & r["code_sha"].str[:6].isin(LEGACY) & r["id"].str.startswith("T1-S2")]["id"] + "|" + r["h"]) -
          set(r[(r["kind"] == "res") & r["id"].str.startswith("T1-S2")]["id"] + "|" + r["h"])))
    print("max|Δ| для np:", np.nanmax(t["abs_diff"]))


if __name__ == "__main__":
    main()
