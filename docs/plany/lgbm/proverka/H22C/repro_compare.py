"""G1/G2: метрики своего кода против H22C_DEV.csv; таблица «автор — проверяющий — Δ»; зёрна; (д); пункт 6 (концентрация)."""
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22C")
import h22c_own as C  # noqa: E402

SCR = "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_h22c/"
PR = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/"
A = pd.read_csv(PR + "rezultat/H22C/H22C_DEV.csv").set_index("id")
Z = pickle.load(open(SCR + "own.pkl", "rb"))
D, S = Z["D"], Z["S"]
SD = C.SEEDS

# id автора -> (кандидат, база, база по зёрнам, кандидат по зёрнам)
PAIRS = {
    "CAP": ("CAP", "S3", "S3.{s}", "CAP.{s}"),
    "CAL": ("CAL", "S3", "S3.{s}", "CAL.{s}"),
    "S4": ("S4", "S3", "S3.{s}", "S4.{s}"),
    "MON.S3@S3": ("MON.S3", "S3", "S3.{s}", "MON.S3.{s}"),
    "MON.ALL@S3": ("MON.ALL", "S3", "S3.{s}", "MON.ALL.{s}"),
    "MON.ALL@S4": ("MON.ALL", "S4", "S4.{s}", "MON.ALL.{s}"),
    "MON25.ALL@S3": ("MON25.ALL", "S3", "S3.{s}", "MON25.ALL.{s}"),
    "MON25.ALL@S4": ("MON25.ALL", "S4", "S4.{s}", "MON25.ALL.{s}"),
    "EQ.S3@S3": ("EQ.S3", "S3", "S3.{s}", "EQ.S3.{s}"),
    "EQ.ALL@S3": ("EQ.ALL", "S3", "S3.{s}", "EQ.ALL.{s}"),
    "EQ.ALL@S4": ("EQ.ALL", "S4", "S4.{s}", "EQ.ALL.{s}"),
    "CAP.c252": ("CAP.c252", "S3", None, None), "CAP.call": ("CAP.call", "S3", None, None),
    "CAL.perm": ("CAL.perm", "S3", None, None), "CAL.pit": ("CAL.pit", "S3", None, None),
    "S4g5": ("S4g5", "S3", None, None), "S4.c252": ("S4.c252", "S3", None, None), "S4.call": ("S4.call", "S3", None, None),
    "S4.perm": ("S4.perm", "S3", None, None), "S4.rev": ("S4.rev", "S3", None, None),
    "MON.c.S3@S3": ("MON.c.S3", "S3", None, None), "MON.c.ALL@S3": ("MON.c.ALL", "S3", None, None), "MON.c.ALL@S4": ("MON.c.ALL", "S4", None, None),
    "EQ.c.ALL@S3": ("EQ.c.ALL", "S3", None, None), "EQ.c.ALL@S4": ("EQ.c.ALL", "S4", None, None),
    "MON25.c.ALL@S4": ("MON25.c.ALL", "S4", None, None),
}
for k in (1.5, 2.0):
    for m in (66, 126):
        for lv in ("L504", "s22"):
            if (k, m, lv) != (2.0, 66, "L504"):
                n = f"CAP.v.{k}.{m}.{lv}"
                PAIRS[n] = (n, "S3", None, None)


def seed_effs(cand, base):
    return [C.metrics(D, S[base.format(s=s)], S[cand.format(s=s)])["eff"] for s in SD]


def main():
    rows = []
    for aid, (c, b, bs, cs) in PAIRS.items():
        m = C.metrics(D, S[b], S[c])
        a = A.loc[aid]
        ye = [a[f"эфф_{y}_%"] for y in range(2017, 2022)]
        r = dict(id=aid, M17_a=a["M17_dev"], M17_o=m["m17"], eff_a=a["эффект_%"], eff_o=m["eff"], d_eff=m["eff"] - a["эффект_%"],
                 yrs_a=a["лет_лучше"], yrs_o=m["years"], tick_a=a["бумаг_лучше"], tick_o=m["tick"], p_a=a["p_DM"], p_o=m["p"],
                 d_p=m["p"] - a["p_DM"], d_M17=m["m17"] - a["M17_dev"], d_year=max(abs(np.array(m["yg"]) - np.array(ye))))
        if bs:
            se = seed_effs(cs, bs)
            r.update(seed_o="/".join(f"{v:+.2f}" for v in se), seed_a=f'{a["зерно_42_%"]:+.2f}/{a["зерно_43_%"]:+.2f}/{a["зерно_44_%"]:+.2f}',
                     d_seed=max(abs(np.array(se) - np.array([a["зерно_42_%"], a["зерно_43_%"], a["зерно_44_%"]]))), seeds_pos=all(v > 0 for v in se))
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(PR + "proverka/H22C/compare_table.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(R[["id", "M17_a", "M17_o", "eff_a", "eff_o", "d_eff", "yrs_a", "yrs_o", "tick_a", "tick_o", "p_a", "p_o", "d_p", "d_year"]].to_string())
    print(R[["id", "seed_a", "seed_o", "d_seed", "seeds_pos"]].dropna().to_string())
    print("max |d_M17|", R["d_M17"].abs().max(), "max |d_eff|", R["d_eff"].abs().max(), "max |d_p|", R["d_p"].abs().max(), "max |d_seed|", R["d_seed"].max(), "max d_year", R["d_year"].max())


if __name__ == "__main__":
    main()
