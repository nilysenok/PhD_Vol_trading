"""П1–П3, П5, П6, П7 своим кодом из parquet. Запись: ../V22_POINT.csv и вывод в stdout."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import vlib as V

OUT = Path(__file__).parent.parent
fr = V.seed_frames(V.l6_files())
L = V.losses(fr)
S = V.strict_L(L)
W = V.nowk(L)
rows = []


def add(k, mine, author):
    rows.append({"item": k, "author": author, "mine": mine, "diff": mine - author})
    print(f"{k:50s} автор {author:.6f} моё {mine:.6f} diff {mine-author:+.2e}")


print("строк osn/strict/nowk:", len(L), len(S), len(W), "дат", L["date"].nunique(), "бумаг", L["ticker"].nunique())
print("строк по годам", L.groupby("year").size().to_dict())
add("M17 osn", V.m17_of(L), 1.05498503778)
add("D1 osn", V.d1_of(L), 1.1010235172)
add("M17 strict", V.m17_of(S), 1.0603615198)
add("D1 strict", V.d1_of(S), 1.10296662836)
add("M17 nowk", V.m17_of(W), 1.07363913654)
add("D1 nowk", V.d1_of(W), 1.10871939179)
rows_n = {"osn": len(L), "strict": len(S), "nowk": len(W)}
print(rows_n)
# зёрна
for s, a in {42: 1.0542, 43: 1.0553, 44: 1.0555}.items():
    add(f"seed {s} osn", V.m17_of(L, f"l{s}"), a)
    print("   strict", V.m17_of(S, f"l{s}"))
# П2
for nm, X, mx, mxt, mn, mnt in (("osn", L, 1.08105362742, "HYDR", 1.03085893891, "MTLR"), ("strict", S, 1.0865425596, "HYDR", 1.03592038795, "MTLR"), ("nowk", W, 1.10027486008, "HYDR", 1.0491986018, "MTLR")):
    q = X.groupby("ticker")["a"].mean()
    w = pd.Series({t: q.drop(t).mean() for t in q.index})
    add(f"LOTO max {nm} ({w.idxmax()} vs {mxt})", float(w.max()), mx)
    add(f"LOTO min {nm} ({w.idxmin()} vs {mnt})", float(w.min()), mn)
    print("   n<=1.1:", int((w <= 1.1).sum()), "sorted top3", w.sort_values(ascending=False).head(3).round(4).to_dict())
    if nm == "osn":
        for t, v in w.sort_values(ascending=False).items():
            print(f"     {t} q={q[t]:.4f} w/o={v:.4f}", end=";")
        print()
# П3 по годам
yy = L.groupby("year")["a"].mean()
y17 = L.groupby(["year", "ticker"])["a"].mean().groupby("year").mean()
tot_rows = L.groupby("year")["a"].sum()
print("пул по годам", yy.round(4).to_dict())
print("М17 по годам", y17.round(4).to_dict())
print("доля 2022 в сумме годовых М17", y17[2022] / y17.sum(), "в сумме пулов", yy[2022] / yy.sum(), "в сумме потерь строк", tot_rows[2022] / tot_rows.sum())
add("share2022 in sum of annual M17", y17[2022] / y17.sum(), 0.535)
add("M17 without 2022", V.m17_of(L, years=[y for y in range(2017, 2026) if y != 2022]), 0.5795)
for y in range(2017, 2026):
    ys = [x for x in range(2017, 2026) if x != y]
    print(f"без {y}: M17 {V.m17_of(L, years=ys):.4f} D1 {V.d1_of(L, years=ys):.4f}")
# П6
q = L.groupby("ticker")["a"].mean().sort_values(ascending=False)
print("по бумагам", q.round(4).to_dict())
pd.DataFrame(rows).to_csv(OUT / "V22_POINT.csv", index=False)
L.to_pickle(Path("/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/e4bfa5d9-529c-4705-a3f5-d82cc04223f3/scratchpad/L_l6.pkl"))
