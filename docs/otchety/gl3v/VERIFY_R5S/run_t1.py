"""Р5-VERS, HAR-J h1, h5: решения (42) своим кодом против decision.json автора."""
import json
import sys

import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5S")
import vboot as B  # noqa: E402
import vlib as V  # noqa: E402
import vsel as S  # noqa: E402

DEC = json.load(open(V.ROOT + "docs/otchety/gl3v/T1/S2/decision.json"))
CANDS = {1: ["C1", "R1", "R2", "F1"], 5: ["P1", "C1", "R1", "F1"]}


def exact(h):
    raw = V.frame(pd.read_parquet(V.RG + f"T1/T1-FULL-FINAL_h{h}.parquet"), h, rv="y", f="f")
    return S.select([raw], h), raw


def main():
    out = []
    for h in (1, 5):
        ex, raw_ex = exact(h)
        print(f"h{h}: точная T1-FULL-FINAL — моя КЛ {ex['pick']}, М17 dev {ex['rows'][ex['pick']]['M17']:.4f} (КЛ1 {ex['rows']['KL1']['M17']:.4f})")
        base = S.final_frames([raw_ex], "KL1")  # точная = FINAL + КЛ1 (карточка, разд. 1)
        for c in CANDS[h]:
            raw = V.frame(pd.read_parquet(V.RG + f"T1/T1s2.{c}.KL0.dev.h{h}.parquet"), h)
            sel = S.select([raw], h, ("KL0",) if c == "C1" else S.ORDER)
            if c == "C1":
                sel["pick"] = "KL0"
            fr = S.final_frames([raw], sel["pick"])
            L = V.pair(fr, base, h, "dev")
            d = B.decision(L, h)
            a = next(s for s in DEC[f"h{h}"]["steps"] if s["cand"] == c)
            out.append({"h": h, "cand": c, "kl_author": a["selected_kl"], "kl_mine": sel["pick"], "m17_author": a["m17_simple"],
                        "m17_mine": V.m17(L, "a"), "loss_author": a["loss_pct"], "loss_mine": d["loss"], "up_author": a["upper90_pct"],
                        "up_replica": d["up_replica"], "up_own": d["up_own_mean"], "up_own_sd": d["up_own_sd"], "up_own_big": d["up_own_big"],
                        "pass_author": a["passed"], "pass_mine": B.verdict(d["loss"], d["up_own_big"])})
            print(out[-1])
    t = pd.DataFrame(out)
    t.to_csv(V.ROOT + "docs/otchety/gl3v/VERIFY_R5S/out_t1.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
