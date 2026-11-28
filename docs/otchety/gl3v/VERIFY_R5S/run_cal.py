"""Р5-VERS, (5): таблицы выбора калибровки на собственном ряде версии (T1 разд. 2, T3 по версиям) против моего пересчёта (T2 — run_t2.py, S2_CAL.csv)."""
import re
import sys

import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5S")
import vlib as V  # noqa: E402
import vrun as R  # noqa: E402
import vsel as S  # noqa: E402

ROOT = V.ROOT + "docs/otchety/gl3v/"


def fl(s):
    return float(s.replace("+", "").replace("−", "-"))


def t1_author():
    out = {}
    for line in open(ROOT + "T1/S2/S2_DEV.md", encoding="utf-8"):
        m = re.match(r"\|\s*(\d)\s*\|\s*(P1|R1|R2|F1)\s*\|\s*КЛ(\w+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*(-?[\d.]+)\s*\|\s*(\d)\s*\|\s*([\d.]+)\s*\|\s*(да|нет)\s*\|", line)
        if m and line.count("|") == 11:
            out[(int(m[1]), m[2], "KL" + m[3])] = (fl(m[4]), fl(m[5]), fl(m[6]), int(m[7]), fl(m[8]), m[9] == "да")
    return out


def t3_author():
    out, cur = {}, None
    for line in open(ROOT + "T3/S2/S2_DEV.md", encoding="utf-8"):
        m = re.match(r"Калибровка `T3S2\.(\w+)`", line)
        if m:
            cur = m[1]
        r = re.match(r"\|\s*(KL\w+)\s*\|\s*([+\-−\d.]+)\s*\|\s*(\d)\s*\|\s*([\d.]+)\s*\|\s*(да|нет)\s*\|\s*(да|нет)\s*\|\s*([\d.]+)\s*\|", line)
        if r and cur:
            out[(cur, r[1])] = (fl(r[7]), fl(r[2]), int(r[3]), fl(r[4]), r[5] == "да")
    return out


def main():
    bad, n = 0, 0
    for (h, c, kl), a in t1_author().items():
        raw = V.frame(pd.read_parquet(V.RG + f"T1/T1s2.{c}.KL0.dev.h{h}.parquet"), h)
        r = S.select([raw], h)["rows"][kl]
        mine = (r["M17"], r["M17"] / (1 - r["rel"] / 100), r["rel"], r["yb"], r["p1"], r["acc"])
        ok = abs(mine[0] - a[0]) < 6e-5 and abs(mine[1] - a[1]) < 6e-5 and abs(mine[2] - a[2]) < 6e-3 and mine[3] == a[3] and abs(mine[4] - a[4]) < 6e-4 and mine[5] == a[5]
        n += 1
        bad += not ok
        if not ok:
            print("T1 расхождение", h, c, kl, mine, a)
    print(f"T1 разд. 2: строк {n}, расхождений {bad}")
    bad3, n3 = 0, 0
    A = t3_author()
    raws = {}
    for cid in sorted({k[0] for k in A}):
        raws[cid] = R.seeds_frames([f"T3/T3S2.{cid}.h5.s{s}.parquet" for s in (42, 43, 44)], 5, "rv", "f")
        rows = S.select(raws[cid], 5)["rows"]
        for (c2, kl), a in A.items():
            if c2 != cid:
                continue
            r = rows[kl]
            ok = abs(r["M17"] - a[0]) < 6e-5 and abs(r["rel"] - a[1]) < 6e-3 and r["yb"] == a[2] and abs(r["p1"] - a[3]) < 6e-4 and r["acc"] == a[4]
            n3 += 1
            bad3 += not ok
            if not ok:
                print("T3 расхождение", cid, kl, r, a)
    print(f"T3 таблицы КЛ: версий {len({k[0] for k in A})}, строк {n3}, расхождений {bad3}")


if __name__ == "__main__":
    main()
