"""G6: п. 5 — устойчивость H22-18.ENSK1.K (и кратко H22-11.ENS.K): зёрна, без 2020, без 2022, DM к F3 на full и 2022–2025, блочный бутстреп, ступени, вклад лет. Описательно."""
import pickle
import sys

import numpy as np
import pandas as pd

P = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22M"
sys.path.insert(0, P)
sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF")
import km_own as Q  # noqa: E402
import kf_stability as KS  # noqa: E402  (qtab, m17, year_contrib — мой прежний код)

O, C = Q.O, Q.C
GOAL = 0.850


def boot(D, fv, f3, B=2000, L=22, seed=5):
    du = np.sort(D["date"].unique())
    idx = np.searchsorted(du, D["date"].to_numpy("datetime64[ns]"))
    T = D["ticker"].astype("category").cat.codes.to_numpy()
    qv, qf = O.ql(D["rv"].to_numpy(), fv), O.ql(D["rv"].to_numpy(), f3)
    nd = len(du)
    sv, sf, cn = np.zeros((nd, 17)), np.zeros((nd, 17)), np.zeros((nd, 17))
    np.add.at(sv, (idx, T), qv)
    np.add.at(sf, (idx, T), qf)
    np.add.at(cn, (idx, T), 1)
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(B):
        starts = rng.integers(0, nd - L + 1, size=int(np.ceil(nd / L)))
        ii = (starts[:, None] + np.arange(L)[None, :]).ravel()[:nd]
        n = cn[ii].sum(0)
        res.append(((sv[ii].sum(0) / n).mean(), (sf[ii].sum(0) / n).mean()))
    return np.array(res)


def report(nm, D, st, key, seeds_key):
    f3, fv = st["main"]["F3"], st["main"][key]
    yr = D["date"].dt.year.to_numpy()
    m22 = yr >= 2022
    print(f"===== {nm} (ряд {key})")
    zs = {s: KS.m17(D, st[s][key]) for s in (42, 43, 44)}
    print(" М17 full по зёрнам MON 42/43/44:", {s: round(v, 6) for s, v in zs.items()}, "| ниже/равно 0,850:", sum(v <= GOAL for v in zs.values()), "из 3 | версия (среднее зёрен):", round(KS.m17(D, fv), 6))
    names = ["F3", "ENS", "SLICE", "FLOOR", "CAP", "CAL"] + (["K1"] if key == "K1" else [])
    prev = None
    line = []
    for k in names:
        v = KS.m17(D, st["main"][k])
        line.append(f"{k} {v:.6f}" + ("" if prev is None else f" ({(v / prev - 1) * 100:+.2f} %)"))
        prev = v
    print(" ступени:", " → ".join(line))
    yc = KS.year_contrib(D, f3, fv)
    tot = KS.m17(D, f3) - KS.m17(D, fv)
    qb, qc = KS.qtab(D, f3), KS.qtab(D, fv)
    yb, ycm = qb.groupby("yr")["q"].mean(), qc.groupby("yr")["q"].mean()
    print(" вклад лет в ΔM17 =", round(tot, 6), "(доли, %):", {int(y): round(float(yc[y] / tot * 100), 1) for y in yc.index}, "| тождество |Δ|", abs(float(yc.sum()) - tot))
    print(" эффект по QLIKE года, %:", {int(y): round((1 - ycm[y] / yb[y]) * 100, 2) for y in yc.index}, "| лет лучше F3:", int((yc > 0).sum()), "из", len(yc))
    print(" DM (NW 21, одностор.) F3 против версии: full p =", round(C.dm_p1(D, f3, fv), 4), "| 2022–2025 p =", round(C.dm_p1(D, f3, fv, mask=m22), 4))
    for nm2, mk in (("full", None), ("без 2020", yr != 2020), ("без 2022", yr != 2022), ("без 2020 и 2022", (yr != 2020) & (yr != 2022)), ("2022–2025", m22), ("2017–2021", ~m22)):
        b, c = KS.m17(D, f3, mk), KS.m17(D, fv, mk)
        print(f"   {nm2:16s} F3 {b:.6f} → {c:.6f} эффект {(1 - c / b) * 100:+.2f} %" + (f" | ≤ 0,850: {c <= GOAL}" if nm2 in ("full", "без 2020", "без 2022") else ""))
    tb, tc = qb.groupby("t")["q"].mean(), qc.groupby("t")["q"].mean()
    print(" бумаг лучше F3 full:", int((tc < tb).sum()), "из 17; хуже:", sorted(tb.index[tc >= tb].tolist()), "| 2022–2025:", int((qc[m22].groupby("t")["q"].mean() < qb[m22].groupby("t")["q"].mean()).sum()), "из 17")
    r = boot(D, fv, f3)
    print(" блочный бутстреп (блок 22, 2000): М17 2,5/50/97,5 %:", np.percentile(r[:, 0], [2.5, 50, 97.5]).round(4), "| P(М17 ≤ 0,850) =", float((r[:, 0] <= GOAL).mean()), "| P(версия лучше F3) =", float((r[:, 0] < r[:, 1]).mean()), "| SE", round(float(r[:, 0].std()), 4))


def main():
    S = pickle.load(open(Q.SCR + "own_full_k.pkl", "rb"))
    D, st = S["D"], S["S"]
    report("H22-18.ENSK1.K", D, st, "K1", None)
    report("H22-11.ENS.K", D, st, "CAL", None)


if __name__ == "__main__":
    main()
