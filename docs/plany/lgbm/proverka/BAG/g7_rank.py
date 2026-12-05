"""G7: место полного набора строк (ENS.K, b = 0) среди 17 реализаций {b = 0, 1…16}: ансамбль (3 зерна и каждое зерно отдельно), каждый член отдельно, шаг 2020 отдельно.
Вероятность ранга при обмениваемости = ранг / 17 (оговорка: полный набор не обмениваем с прореженным; поэтому дополнительно z к распределению одиночных и ранги по 6 парам член × зерно)."""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_lib as L  # noqa: E402
import bag_world as W  # noqa: E402

ME = L.REPO / "docs/plany/lgbm/proverka/BAG"


def rank_line(label: str, vals: np.ndarray) -> dict:
    """vals[0] — полный набор, vals[1:] — 16 прореженных; ранг 1 = наименьший (лучший) QLIKE."""
    x0, rest = float(vals[0]), np.asarray(vals[1:], float)
    rank = 1 + int((rest < x0).sum())
    z = (x0 - rest.mean()) / rest.std(ddof=1)
    t = (x0 - rest.mean()) / (rest.std(ddof=1) * np.sqrt(1 + 1 / len(rest)))
    return {"что": label, "полный": x0, "min_16": rest.min(), "медиана_16": float(np.median(rest)), "max_16": rest.max(), "ранг_из_17": rank, "P(ранг ≤ r)=r/17": rank / 17,
            "z": z, "P_t15": float(stats.t.cdf(t, len(rest) - 1))}


def main() -> int:
    pr, X, ylog, cols = L.build_matrix()
    w = W.World(pr)
    y20 = (w.D["date"].dt.year == 2020).to_numpy()
    n20 = ~y20
    rows = []
    # 1. ансамбль, 3 зерна и по зёрнам
    for scope, seeds in (("3 зерна", L.SEEDS), ("зерно 42", (42,)), ("зерно 43", (43,)), ("зерно 44", (44,))):
        E = [w.stages(w.lnf([("full" if b == 0 else "main", s, b) for s in seeds], "F3"), w.lnf([("full" if b == 0 else "main", s, b) for s in seeds], "MON"))["CAL"] for b in range(0, 17)]
        for nm, mask in (("dev", None), ("2020", y20), ("без 2020", n20)):
            rows.append(rank_line(f"ансамбль под слоями, {scope}, М17 {nm}", np.array([w.m17(f, mask) for f in E])))
        if scope == "3 зерна":
            for Y in (2017, 2018, 2019, 2021):
                rows.append(rank_line(f"ансамбль под слоями, {scope}, М17 {Y}", np.array([w.m17(f, (w.D['date'].dt.year == Y).to_numpy()) for f in E])))
        if len(seeds) == 1:
            ref = w.m17(E[0], y20)
            print(f"{scope}: «плохо» (М17 2020 > 1,10 × полного {ref:.4f}) среди b = 1…16 при доле 2 % дат: {sum(w.m17(f, y20) > 1.10 * ref for f in E[1:])} из 16")
    # 2. члены отдельно (без слоёв), 3 зерна и по зёрнам
    for member in L.MEMBERS:
        for scope, seeds in (("3 зерна", L.SEEDS), ("зерно 42", (42,)), ("зерно 43", (43,)), ("зерно 44", (44,))):
            Lf = [np.exp(w.lnf([("full" if b == 0 else "main", s, b) for s in seeds], member)) for b in range(0, 17)]
            for nm, mask in (("dev", None), ("2020", y20), ("без 2020", n20)):
                rows.append(rank_line(f"член {member} сам по себе (без слоёв), {scope}, М17 {nm}", np.array([w.m17(f, mask) for f in Lf])))
    # 3. замена одного члена (другой — полный набор), под слоями, 3 зерна
    f3_0, mo_0 = w.lnf([("full", s, 0) for s in L.SEEDS], "F3"), w.lnf([("full", s, 0) for s in L.SEEDS], "MON")
    for member in L.MEMBERS:
        E = [w.stages(*((w.lnf([("full" if b == 0 else "main", s, b) for s in L.SEEDS], "F3"), mo_0) if member == "F3" else (f3_0, w.lnf([("full" if b == 0 else "main", s, b) for s in L.SEEDS], "MON"))))["CAL"] for b in range(0, 17)]
        for nm, mask in (("dev", None), ("2020", y20), ("без 2020", n20)):
            rows.append(rank_line(f"ансамбль со сменой только {member} (другой член — полный набор), М17 {nm}", np.array([w.m17(f, mask) for f in E])))
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print(T.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    T.to_csv(ME / "PROV_G7_rank.csv", index=False, float_format="%.6f")
    solo = T[T["что"].str.contains("сам по себе") & T["что"].str.contains("зерно")]
    print("члены × зёрна (6 пар), М17 2020: ранги", solo[solo["что"].str.contains("2020") & ~solo["что"].str.contains("без")]["ранг_из_17"].tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())
