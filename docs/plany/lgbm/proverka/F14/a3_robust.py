"""G5: H5-7.SREZ — прочность. Эффект по годам и бумагам, вклады лет в разность М17 (Σ = разность), без 2020 / 2022 / 2021+2022, DM к GF175 на full и подпериодах
(определение проекта STAT: D_t = Σ_i (L_база − L_версия)/(17 n_i) по датам, лаг h−1+⌈4(T/100)^{2/9}⌉, Бартлетт, HLN, Стьюдент T−1, одностороннее), бутстрап по датам
(iid и блоки 5 / 22) P(версия ≤ GF175), по зёрнам. Ряды — мои (a1, совпали с автором до 2e-13)."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import math

import numpy as np
import pandas as pd
from scipy import stats as sps

import h5lib as H

M = pd.read_parquet(H.SCR / "h5_mine.parquet")
Fs = [M[f"F_s{s}"].to_numpy() for s in H.SEEDS]
Gs = [M[f"G_s{s}"].to_numpy() for s in H.SEEDS]
Lb, Lc = H.lossy(M, Fs), H.lossy(M, Gs)
assert (Lb["date"].to_numpy() == Lc["date"].to_numpy()).all() and (Lb["ticker"].to_numpy() == Lc["ticker"].to_numpy()).all()
mb, mc = H.m17(Lb), H.m17(Lc)
diff = mb - mc
print(f"М17 full: GF175 {mb:.6f}, версия {mc:.6f}, разность {diff:.6f}, эффект {100 * (1 - mc / mb):+.3f} %, строк {len(Lb)}")


def eff(sub_b, sub_c):
    b, c = H.m17(sub_b), H.m17(sub_c)
    return b, c, 100 * (1 - c / b)


def dm(D, h=5):
    D = np.asarray(D, float)
    T = len(D)
    lag = h - 1 + math.ceil(4 * (T / 100.0) ** (2 / 9))
    xc = D - D.mean()
    v = float(xc @ xc) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(xc[k:] @ xc[:-k]) / T
    t = D.mean() / math.sqrt(v / T) * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return t, float(sps.t.sf(t, T - 1)), lag, T


# --- вклады лет, Σ = разность
n = Lb.groupby("ticker")["L"].transform("size").to_numpy(float)
Lb["D"] = (Lb["L"].to_numpy() - Lc["L"].to_numpy()) / (17 * n)
cy = Lb.groupby("yr")["D"].sum()
ident = abs(math.fsum(cy.to_numpy()) - diff)
rows = []
for y in H.YEARS:
    sb, sc = Lb[Lb["yr"] == y], Lc[Lc["yr"] == y]
    b, c, e = eff(sb, sc)
    rest = Lb[Lb["yr"] != y]
    drest, _, _ = (rest["D"].sum(), 0, 0)
    ex_b, ex_c, ex_e = eff(Lb[Lb["yr"] != y], Lc[Lc["yr"] != y])
    rows.append({"год": y, "строк": len(sb), "М17_года_GF175": b, "М17_года_версия": c, "эффект_года_%": e, "вклад_в_разность_М17": cy[y], "доля_разности_%": 100 * cy[y] / diff,
                 "разность_без_вклада_года": diff - cy[y], "М17_без_года_GF175": ex_b, "М17_без_года_версия": ex_c, "эффект_без_года_%": ex_e})
Y = pd.DataFrame(rows)
Y.to_csv(H.OUT / "H5_GODY_VKLAD.csv", index=False)
print(f"Σ вкладов {math.fsum(cy.to_numpy()):.12f} = разность {diff:.12f}; |Δ| = {ident:.2e}")
print(Y[["год", "строк", "эффект_года_%", "вклад_в_разность_М17", "доля_разности_%", "эффект_без_года_%"]].round(4).to_string(index=False))

# --- без 2020, без 2022, без 2021+2022, без 2022 хвоста
sub = []
for nm, keep in (("full", lambda d: d.index == d.index), ("без 2020", lambda d: d["yr"] != 2020), ("без 2022", lambda d: d["yr"] != 2022), ("без 2021 и 2022", lambda d: ~d["yr"].isin([2021, 2022])),
                 ("только 2017–2021 (дата)", lambda d: d["yr"] <= 2021), ("только 2022–2025", lambda d: d["yr"] >= 2022), ("только 2023–2025", lambda d: d["yr"] >= 2023)):
    kb, kc = Lb[keep(Lb)], Lc[keep(Lc)]
    b, c, e = eff(kb, kc)
    Dd = kb.assign(D=(kb["L"].to_numpy() - kc["L"].to_numpy()) / (17 * kb.groupby("ticker")["L"].transform("size").to_numpy(float))).groupby("date")["D"].sum().sort_index()
    t, p, lag, T = dm(Dd.to_numpy())
    sub.append({"окно": nm, "строк": len(kb), "М17_GF175": b, "М17_версия": c, "эффект_%": e, "DM_HLN": t, "p_односторонний": p, "лаг": lag, "T_дат": T})
S = pd.DataFrame(sub)
S.to_csv(H.OUT / "H5_OKNA_DM.csv", index=False)
print(S.round(6).to_string(index=False))

# --- сверка моей DM с закрытой функцией проекта
from models_v2.gl3v.stat import core as sc  # noqa: E402
Dfull = Lb.groupby("date")["D"].sum().sort_index().to_numpy()
ref = sc.dm_from_d(Dfull, 5)
t, p, lag, T = dm(Dfull)
dp = abs(p - ref["p1"])
print(f"сверка DM full с stat.core.dm_from_d(h=5): моё t={t:.9f} p={p:.9g} лаг {lag}; проекта t={ref['dm_hln']:.9f} p={ref['p1']:.9g} лаг {ref['lag']}; |Δp| = {dp:.1e}")

# --- бутстрап по датам
x = Lb.groupby("date")["D"].sum().sort_index().to_numpy()
bs = []
for blk in (1, 5, 22):
    r = H.boot(x, B=4000, block=blk) * len(x)  # сумма D по T перевыбранным датам — оценка разности М17
    bs.append({"блок": blk, "среднее_разности": float(r.mean()), "ст_откл": float(r.std()), "q2.5": float(np.quantile(r, .025)), "q97.5": float(np.quantile(r, .975)), "P(версия ≤ GF175)": float((r >= 0).mean())})
B = pd.DataFrame(bs)
B.to_csv(H.OUT / "H5_BUTSTREP.csv", index=False)
print("разность М17 исходная", round(diff, 6))
print(B.round(5).to_string(index=False))
# по годам: бутстрап P(эффект года ≤ 0) не считаю — только вклады; по зёрнам:
zr = []
for i, s in enumerate(H.SEEDS):
    a, g = H.lossy(M, [Fs[i]]), H.lossy(M, [Gs[i]])
    zr.append({"зерно": s, "эффект_%": 100 * (1 - H.m17(g) / H.m17(a)), **{f"{y}": 100 * (1 - H.year_table(g)[y] / H.year_table(a)[y]) for y in H.YEARS}})
Z = pd.DataFrame(zr)
Z.to_csv(H.OUT / "H5_ZERNA_GODY.csv", index=False)
print(Z.round(3).to_string(index=False))

# --- по бумагам, full и 2022–2025
tr = []
for t_ in sorted(set(Lb["ticker"])):
    r = {"бумага": t_}
    for nm, f in (("full", lambda d: d.index == d.index), ("2017–2021", lambda d: d["yr"] <= 2021), ("2022–2025", lambda d: d["yr"] >= 2022)):
        kb, kc = Lb[(Lb["ticker"] == t_) & f(Lb)], Lc[(Lc["ticker"] == t_) & f(Lc)]
        r[f"эффект_{nm}_%"] = 100 * (1 - kc["L"].mean() / kb["L"].mean())
    tr.append(r)
T_ = pd.DataFrame(tr)
T_.to_csv(H.OUT / "H5_BUMAGI.csv", index=False)
print(T_.round(3).to_string(index=False))
print("бумаг лучше GF175: full", int((T_["эффект_full_%"] > 0).sum()), "; 2017–2021", int((T_["эффект_2017–2021_%"] > 0).sum()), "; 2022–2025", int((T_["эффект_2022–2025_%"] > 0).sum()))
# концентрация: вклад 2022 по бумагам (кто платит)
y22 = Lb[Lb["yr"] == 2022].groupby("ticker")["D"].sum() * 17
print("вклад 2022 в разность по бумагам (в единицах М17 бумаги, ×17 к общему вкладу):")
print(y22.sort_values().round(5).to_string())
ok = ident <= 1e-12 and dp <= 1e-9
print("G5", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
