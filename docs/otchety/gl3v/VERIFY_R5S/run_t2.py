"""Р5-VERS, XGBoost h5 и h22: решения (42) своим кодом против S2_DEV.md и S2_CAL.csv автора."""
import sys

import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5S")
import vlib as V  # noqa: E402
import vrun as R  # noqa: E402
import vsel as S  # noqa: E402

CANDS = {5: ["F7", "F4", "D4", "D3", "D2", "D1", "T80", "T65", "G100", "R2", "K2", "K3", "K4"],
         22: ["F7", "F4", "F3", "F1", "D6", "D4", "T40", "G51", "R2", "R3", "K3"]}
BASE = {5: "U/T2U.Kv.r2_h5_s{s}.parquet", 22: "U/T2U.Kv_h22_s{s}.parquet"}


def raw_of(path: str, h: int) -> list:
    return R.seeds_frames([path.format(s=s) for s in (42, 43, 44)], h, "y", "F")


def main():
    md = R.parse_md_rows(V.ROOT + "docs/otchety/gl3v/T2/S2/S2_DEV.md")
    cal_a = pd.read_csv(V.ROOT + "docs/otchety/gl3v/T2/S2/S2_CAL.csv")
    rows, cals = [], []
    for h in (5, 22):
        braw = raw_of(BASE[h], h)
        bsel = S.select(braw, h)
        print(f"h{h}: база T2U — моя КЛ {bsel['pick']}, М17 dev {bsel['rows'].get(bsel['pick'], {'M17': bsel['M17_KL0']})['M17']:.4f}")
        base = S.final_frames(braw, bsel["pick"])
        d1 = None
        for c in CANDS[h]:
            raw = raw_of(f"U/T2S2/{c}_h{h}_s{{s}}.parquet", h)
            row, cal = R.run(f"T2S2.{c}", raw, h, base)
            a = md[(f"h{h}", f"T2S2.{c}")]
            row |= {"kl_author": a[2], "m17_author": R.num(a[3]), "loss_author": R.num(a[4]), "up_author": R.num(a[5]), "verdict_author": a[9][:12]}
            rows.append(row)
            cals.append(cal)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            if h == 5 and c == "D1":
                d1 = S.final_frames(raw, row["kl"])
        if h == 5:  # (92): D1 принята и точнее базы — дополнительно сравнение с D1
            for c in CANDS[h]:
                if c in ("D1", "D2", "D3", "D4"):
                    continue
                raw = raw_of(f"U/T2S2/{c}_h5_s{{s}}.parquet", 5)
                row, _ = R.run(f"T2S2.{c} против D1", raw, 5, d1)
                rows.append(row)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(R.OUT + "out_t2.csv", index=False)
    cal = pd.concat(cals)
    cal["id"] = cal["id"].astype(str)
    m = cal.merge(cal_a.assign(id=cal_a["id"].astype(str)), left_on=["id", "h", "variant"], right_on=["id", "h", "variant"], how="left",
                  suffixes=("", "_a"))
    m["dM17"] = (m["M17"] - m["M17_dev"]).abs()
    m["acc_mismatch"] = m["acc"].astype(int) != m["accepted"]
    m.to_csv(R.OUT + "out_t2_cal.csv", index=False)
    print("варианты КЛ: строк", len(m), "max|ΔM17|", m["dM17"].max(), "расхождений accepted", int(m["acc_mismatch"].sum()))


if __name__ == "__main__":
    main()
