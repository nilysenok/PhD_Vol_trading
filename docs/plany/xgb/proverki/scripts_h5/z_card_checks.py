"""Сверка текста карточки KARTOCHKA_XL6K1.md (разделы 3, 6, 7) с моими числами (VH5_A_*.csv, VH5_E_DM.csv, VH5_B_TREES.csv): округление и вёрстка не искажают числа csv. Пишет VH5_Z_CARD.csv."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import vh5lib as V  # noqa: E402

CARD = (V.ROOT / "docs/plany/xgb/h5/KARTOCHKA_XL6K1.md").read_text(encoding="utf-8")
LAB = {"XL6·К1": "XL6K1", "XL6·К0": "XL6K0", "UPR8.XG5.I5·К1": "I5K1", "T2S2.D1·К1": "D1K1", "T2S5.K2·К1 (база В2)": "K2K1"}
WCOL = ["dev", "full", "full_strict", "y2019", "y2022_2025"]
f4 = lambda x: f"{x:.4f}".replace(".", ",")  # noqa: E731
f3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731


def rows_after(title: str, n: int) -> list:
    i = CARD.index(title)
    lines = [ln for ln in CARD[i:].splitlines() if ln.startswith("| ") and "---" not in ln]
    return [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[1:1 + n]]


def main():
    A = pd.read_csv(V.OUTDIR / "VH5_A_WINDOWS.csv").set_index(["series", "window"])
    out = []
    for metric, title in (("m17_mine", "**М17**"), ("d1_mine", "**D1**")):
        for r in rows_after(title, 5):
            s = LAB[r[0]]
            for w, cell in zip(WCOL, r[1:]):
                out.append({"table": f"разд.3 {metric}", "series": s, "window": w, "card": cell, "mine": f4(A.loc[(s, w), metric]), "match": cell == f4(A.loc[(s, w), metric])})
    D = pd.read_csv(V.OUTDIR / "VH5_E_DM.csv")
    wmap = {"dev": "dev", "full основное": "full", "full строгое": "full_strict", "2019": "y2019", "2022–2025": "y2022_2025"}
    i = CARD.index("| База | Окно |")
    for ln in CARD[i:].splitlines()[2:12]:
        c = [x.strip() for x in ln.strip("|").split("|")]
        ref = {"UPR8.XG5.I5·К1": "I5K1", "T2S2.D1·К1": "D1K1"}[c[0]]
        w = next(v for k, v in wmap.items() if c[1].startswith(k))
        d = D[(D.ref == ref) & (D.window == w)].iloc[0]
        mine = [str(int(d.n_rows)), f4(d.m17_a), f4(d.m17_b), f"{d.rel_pct:+.3f}".replace(".", ","), f3(d.dm_hln), f4(d.p1), f4(d.p_rev), f4(d.p_two)]
        for k, (a, b) in enumerate(zip(c[2:10], mine)):
            if k == 3:
                a, b = a.replace("+", ""), b.replace("+", "")
            out.append({"table": "разд.7 DM", "series": ref, "window": w, "card": a, "mine": b, "match": a == b})
    T = pd.read_csv(V.OUTDIR / "VH5_B_TREES.csv")
    j = CARD.index("| Якорь |")
    for ln in CARD[j:].splitlines()[2:11]:
        c = [x.strip() for x in ln.strip("|").split("|")]
        for s, cell in zip((42, 43, 44), c[1:]):
            t = int(T[(T.seed == s) & (T.anchor == int(c[0]))]["trees"].iloc[0])
            out.append({"table": "разд.6 деревья/листья", "series": f"s{s}", "window": c[0], "card": cell, "mine": f"{t} / {2 * t}", "match": cell == f"{t} / {2 * t}"})
    dev = T[T.anchor <= 2021]
    checks = {"среднее деревьев 180,1": (f"{T['trees'].mean():.1f}".replace(".", ","), "180,1"), "dev среднее деревьев 182,9": (f"{dev['trees'].mean():.1f}".replace(".", ","), "182,9"),
              "листьев среднее 360,2": (f"{2 * T['trees'].mean():.1f}".replace(".", ","), "360,2"), "деревьев min–max": (f"{T['trees'].min()}–{T['trees'].max()}", "101–200")}
    for k, (a, b) in checks.items():
        out.append({"table": "разд.6 сводка", "series": "XL6K1", "window": k, "card": b, "mine": a, "match": a == b})
    R = pd.DataFrame(out)
    V.save_csv(R, "VH5_Z_CARD.csv")
    print(R.groupby("table")["match"].agg(["sum", "count"]))
    print(R[~R["match"]].to_string())


if __name__ == "__main__":
    main()
