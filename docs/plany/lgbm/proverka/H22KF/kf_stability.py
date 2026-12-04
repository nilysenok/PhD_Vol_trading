"""G4: устойчивость результата ворот (описательно): зёрна, ступени, вклад лет (тождество), DM, без 2022 / без 2020, бумаги, 2022–2025; блочный бутстреп M17."""
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF")
import kf_own as Q  # noqa: E402

O, C = Q.O, Q.C
OUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF/"
GOAL = 0.850


def qtab(D, f):
    return pd.DataFrame({"t": D["ticker"].to_numpy(), "yr": D["date"].dt.year.to_numpy(), "q": O.ql(D["rv"].to_numpy(), f)})


def m17(D, f, mask=None):
    q = qtab(D, f)
    return float(q[mask].groupby("t")["q"].mean().mean() if mask is not None else q.groupby("t")["q"].mean().mean())


def year_contrib(D, fb, fc):
    """Вклад года y в ΔM17 = M17(base) − M17(cand): (1/17) Σ_t (1/n_t) Σ_{строки года y бумаги t} (q_b − q_c); сумма по годам = ΔM17 тождественно."""
    qb, qc = qtab(D, fb), qtab(D, fc)
    n = qb.groupby("t")["q"].transform("size").to_numpy()
    w = (qb["q"].to_numpy() - qc["q"].to_numpy()) / n / qb["t"].nunique()
    return pd.Series(w).groupby(qb["yr"].to_numpy()).sum()


def main():
    S = pickle.load(open(Q.SCR + "own_full.pkl", "rb"))
    D, st, g2 = S["D"], S["S"], S["g2"]
    f3, fv = st["main"]["F3"], st["main"]["K1"]
    yr = D["date"].dt.year.to_numpy()
    out = []
    # --- 1) зёрна ---
    print("== зёрна (ансамбль F3 s0 × MON зерна s, все слои, K1)")
    for s in (42, 43, 44):
        v = m17(D, st[s]["K1"])
        print(" зерно", s, round(v, 6), "ниже 0,850:", v <= GOAL)
    print(" среднее по трём зёрнам MON (версия):", round(m17(D, fv), 6))
    # --- 2) ступени ---
    print("== ступени M17 full (основной ряд)")
    names = ["F3", "ENS", "SLICE", "FLOOR", "CAP", "CAL", "K1"]
    prev = None
    for k in names:
        v = m17(D, st["main"][k])
        print(f" {k:6s} {v:.6f}", "" if prev is None else f"шаг {v - prev:+.6f} ({(v / prev - 1) * 100:+.2f} %)", f"к F3 {(1 - v / m17(D, f3)) * 100:+.2f} %")
        out.append(dict(step=k, m17=v, d_prev=0 if prev is None else v - prev))
        prev = v
    # --- 3) вклад лет ---
    print("== вклад лет в ΔM17 = M17(F3) − M17(версия)")
    yc = year_contrib(D, f3, fv)
    d_tot = m17(D, f3) - m17(D, fv)
    qb, qc = qtab(D, f3), qtab(D, fv)
    ymean_b, ymean_c = qb.groupby("yr")["q"].mean(), qc.groupby("yr")["q"].mean()
    for y in yc.index:
        print(f" {y}: вклад {yc[y]:+.6f} ({yc[y] / d_tot * 100:5.1f} % разности); эффект по годам (QLIKE строк года) {(1 - ymean_c[y] / ymean_b[y]) * 100:+.2f} %")
    print(" сумма вкладов", round(float(yc.sum()), 9), "ΔM17", round(d_tot, 9), "тождество |Δ|", abs(float(yc.sum()) - d_tot))
    print(" лет с улучшением:", int((yc > 0).sum()), "из", len(yc))
    # по ступеням вклад лет (ENS only, K1 only)
    for k in ("ENS", "CAL", "K1"):
        yk = year_contrib(D, f3, st["main"][k])
        print(f" вклад лет F3 → {k}:", {int(y): round(float(v), 5) for y, v in yk.items()})
    # --- 4) DM ---
    print("== DM (NW lag 21, односторонний): F3 против версии")
    m22 = yr >= 2022
    print(" full p =", C.dm_p1(D, f3, fv), "| 2022–2025 p =", C.dm_p1(D, f3, fv, mask=m22))
    print(" ENS (без слоёв и K1) против F3 full p =", C.dm_p1(D, f3, st["main"]["ENS"]), "| 2022–2025:", C.dm_p1(D, f3, st["main"]["ENS"], mask=m22))
    print(" K1 над CAL (версия против ансамбля-слои) full p =", C.dm_p1(D, st["main"]["CAL"], fv), "| 2022–2025:", C.dm_p1(D, st["main"]["CAL"], fv, mask=m22))
    # --- 5) без 2022, без 2020, 2022–2025 ---
    print("== подвыборки: M17 F3 → версия, эффект %")
    for nm, mk in (("full", None), ("без 2022", yr != 2022), ("без 2020", yr != 2020), ("2022–2025", m22), ("2017–2021", ~m22), ("без 2020 и 2022", (yr != 2020) & (yr != 2022))):
        b, c = m17(D, f3, mk), m17(D, fv, mk)
        print(f" {nm:16s} F3 {b:.6f} версия {c:.6f} эффект {(1 - c / b) * 100:+.2f} %" + (f" | версия ≤ 0,850: {c <= GOAL}" if nm in ("без 2022", "без 2020", "full") else ""))
    # --- 6) бумаги ---
    tb, tc = qb.groupby("t")["q"].mean(), qc.groupby("t")["q"].mean()
    print("== бумаг лучше F3 (full):", int((tc < tb).sum()), "из 17; хуже:", sorted(tb.index[tc >= tb].tolist()))
    tb2, tc2 = qb[m22].groupby("t")["q"].mean(), qc[m22].groupby("t")["q"].mean()
    print("   2022–2025:", int((tc2 < tb2).sum()), "из 17; хуже:", sorted(tb2.index[tc2 >= tb2].tolist()))
    # --- 7) блочный бутстреп по датам (блок 22), M17 версии и разности с F3 ---
    du = np.sort(D["date"].unique())
    idx = np.searchsorted(du, D["date"].to_numpy("datetime64[ns]"))
    T = D["ticker"].astype("category").cat.codes.to_numpy()
    qv, qf = O.ql(D["rv"].to_numpy(), fv), O.ql(D["rv"].to_numpy(), f3)
    nd, B, L = len(du), 2000, 22
    sv = np.zeros((nd, 17)); sf = np.zeros((nd, 17)); cn = np.zeros((nd, 17))
    np.add.at(sv, (idx, T), qv); np.add.at(sf, (idx, T), qf); np.add.at(cn, (idx, T), 1)
    rng = np.random.default_rng(5)
    res = []
    for _ in range(B):
        starts = rng.integers(0, nd - L + 1, size=int(np.ceil(nd / L)))
        ii = (starts[:, None] + np.arange(L)[None, :]).ravel()[:nd]
        n = cn[ii].sum(0)
        res.append((sv[ii].sum(0) / n).mean())
        res[-1] = (res[-1], (sf[ii].sum(0) / n).mean())
    r = np.array(res)
    print("== блочный бутстреп (блок 22 даты, 2000): M17 версии 2,5/50/97,5 %:", np.percentile(r[:, 0], [2.5, 50, 97.5]).round(4), "| P(M17 ≤ 0,850):", float((r[:, 0] <= GOAL).mean()),
          "| P(версия лучше F3):", float((r[:, 0] < r[:, 1]).mean()), "| SE M17:", float(r[:, 0].std()))
    # --- 8) прочее: 374 строк 2022 календарь, поправка календаря на 396 строк ---
    df396 = pickle.load(open(Q.SCR + "strange.pkl", "rb"))["df396"]
    sh = np.abs(np.log(st["main"]["CAL"][df396.index.to_numpy()]) - np.log(st["main"]["CAP"][df396.index.to_numpy()]))
    print("== реальный сдвиг календаря ln(CAL/CAP) на 396 строках: макс", float(sh.max()), "среднее", float(sh.mean()), "| на всех строках макс:",
          float(np.abs(np.log(st["main"]["CAL"]) - np.log(st["main"]["CAP"])).max()))
    pd.DataFrame(out).to_csv(OUT + "kf_stupeni.csv", index=False)


if __name__ == "__main__":
    main()
