"""Р5-VERS, «попробуй сломать» (37): КЛ базы, взятая вместо КЛ собственного ряда, меняет потерю и верхнюю границу — проверка различает."""
import sys

import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5S")
import vboot as B  # noqa: E402
import vlib as V  # noqa: E402
import vrun as R  # noqa: E402
import vsel as S  # noqa: E402


def one(label, raw, h, base, own_kl, borrowed):
    out = []
    for kl in (own_kl, borrowed):
        L = V.pair(S.final_frames(raw, kl), base, h, "dev")
        d = B.decision(L, h, own_seeds=(101,), big=2000)
        out.append((kl, round(d["loss"], 3), round(d["up_replica"], 3), B.verdict(d["loss"], d["up_replica"])))
    print(label, "своя КЛ:", out[0], "| чужая КЛ базы:", out[1], "| вердикт меняется" if out[0][3] != out[1][3] else "| вердикт тот же")


def main():
    # XGBoost h5: база T2U.Kv.r2 + КЛ1; T65 (КЛ4 своя)
    bt = R.seeds_frames([f"U/T2U.Kv.r2_h5_s{s}.parquet" for s in (42, 43, 44)], 5, "y", "F")
    base = S.final_frames(bt, "KL1")
    for c in ("T65", "R2", "K2"):
        raw = R.seeds_frames([f"U/T2S2/{c}_h5_s{s}.parquet" for s in (42, 43, 44)], 5, "y", "F")
        one(f"XGB h5 {c}", raw, 5, base, "KL4", "KL1")
    # LightGBM h5: база L4 + КЛ1; T100 (КЛ4 своя)
    bl = R.seeds_frames([f"U/Us.L4.h5.s{s}.parquet" for s in (42, 43, 44)], 5, "rv", "f")
    raw = R.seeds_frames([f"T3/T3S2.T100.h5.s{s}.parquet" for s in (42, 43, 44)], 5, "rv", "f")
    one("LGB h5 T100", raw, 5, S.final_frames(bl, "KL1"), "KL4", "KL1")
    # HAR-J h5: точная + КЛ1; R1 (КЛ2 своя), F1 (КЛ0 своя)
    ex = V.frame(pd.read_parquet(V.RG + "T1/T1-FULL-FINAL_h5.parquet"), 5, rv="y", f="f")
    for c, own in (("R1", "KL2"), ("F1", "KL0"), ("C1", "KL0")):
        one(f"HAR-J h5 {c}", [V.frame(pd.read_parquet(V.RG + f"T1/T1s2.{c}.KL0.dev.h5.parquet"), 5)], 5, S.final_frames([ex], "KL1"), own, "KL1")


if __name__ == "__main__":
    main()
