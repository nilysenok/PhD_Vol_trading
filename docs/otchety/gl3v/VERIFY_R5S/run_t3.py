"""Р5-VERS, LightGBM h5: решения (42) своим кодом против S2_DECISIONS.json автора."""
import json
import sys

import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5S")
import vlib as V  # noqa: E402
import vrun as R  # noqa: E402
import vsel as S  # noqa: E402

H = 5
# (кандидат, ряд, база): цепочка карточки — база = наиболее точная принятая на момент счёта (59)
STEPS = [("KL0", "L4", "L4"), ("F12", "F12", "L4"), ("T100", "T100", "L4"), ("M250", "M250", "L4"), ("H1", "H1", "L4"), ("R2", "R2", "H1"),
         ("R4", "R4", "R2")]


def raw_of(cid: str) -> list:
    p = "U/Us.L4.h5.s{s}.parquet" if cid == "L4" else f"T3/T3S2.{cid}.h5.s{{s}}.parquet"
    return R.seeds_frames([p.format(s=s) for s in (42, 43, 44)], H, "rv", "f")


def main():
    dec = {d["id"]: d for d in json.load(open(V.ROOT + "docs/otchety/gl3v/T3/S2/S2_DECISIONS.json"))["decisions"]}
    print("id автора:", sorted(dec))
    raws, picks, rows = {}, {}, []
    for cid, series, bid in STEPS:
        raws[series] = raws.get(series) or raw_of(series)
        if bid not in picks:
            picks[bid] = S.select(raws[bid], H)["pick"]
        base = S.final_frames(raws[bid], picks[bid])
        a = next(v for k, v in dec.items() if k.endswith(cid))
        if cid == "KL0":
            row, cal = R.run("T3S2.KL0", raws["L4"], H, base, force="KL0")
        else:
            row, cal = R.run(f"T3S2.{cid}", raws[series], H, base)
            picks[series] = row["kl"]
        row |= {"base": f"{bid}+{picks[bid]}", "kl_author": a["pick"], "m17_author": a["ni"]["m17_simple"], "loss_author": a["ni"]["loss_pct"],
                "up_author": a["ni"]["upper90_pct"], "pass_author": a["ni"]["accepted"], "base_author": f'{a["base_id"]}+{a["base_kl"]}'}
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv(R.OUT + "out_t3.csv", index=False)


if __name__ == "__main__":
    main()
