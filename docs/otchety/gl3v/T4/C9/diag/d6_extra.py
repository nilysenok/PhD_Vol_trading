"""C9 диагностика, дополнение (arhitektor, Р7-ARH9, (71)); только dev, сохранённые ряды; stdout.
h1: совместный корректор пула ядер (оракул a, b и (б-П)); доверие B0 ↔ LIN по состоянию; HX1 (XGBoost `T2S3.S1`, зерно 42).
h5: внутренний перенос M10-поправки h1 (только часть HH½ сверх пула ядер h1); контроль того же уровня для F5c; P5i (б-П) по бумаге.
h22: HS22 при κ = ⅓ против контроля того же уровня и PIT-плацебо.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C9/diag/d6_extra.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c9_common as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
u1 = C.unit("T4C8H1.unit_h1_O.pkl")
u5 = C.unit("T4C8H5.unit_h5_O.pkl")
u22 = C.unit("T4C8H22.unit_h22_O.pkl")
k1, k5, k22 = u1["key"], u5["key"], u22["key"]
y1, y5, y22 = (k["y"].to_numpy() for k in (k1, k5, k22))


def to_key(k_from, v, k_to, fill):
    df = pd.DataFrame({"date": k_from["date"], "ticker": k_from["ticker"], "v": v})
    m = k_to[["date", "ticker"]].merge(df, on=["date", "ticker"], how="left", validate="one_to_one")
    ok = ~m["v"].isna().to_numpy()
    return np.where(ok, m["v"].to_numpy(), fill), ok


def lev_ctrl(k, a, b, kap):
    """Контроль того же уровня: ln a + κ·(скользящее среднее ln(b/a) по 252 прошлым строкам бумаги)."""
    d = pd.Series(b - a).groupby(k["ticker"].to_numpy()).transform(lambda v: v.shift(1).rolling(252, min_periods=60).mean())
    return a + kap * d.fillna(0).to_numpy()


def add(k, y, h, name, lf, base, bn):
    print(C.fmt(C.row(k, y, base, lf, h, name, bn)))


# ================= h1
HH = C.as_ln(u1["series"]["F"])
B0, LIN, F0, L = (C.as_ln(u1["col"][c]) for c in ("lb0", "llin", "lf0", "ll"))
pool = 0.5 * (F0 + L)
cD, cC = B0 - L, LIN - F0
print("######## h1, база HH½")
print(C.HEAD)
tk = k1["ticker"].to_numpy()
grid = np.round(np.arange(0, 1.21, 0.05), 2)


def m17_ab(m, a, b):
    return pd.Series(C.qlike(y1[m], pool[m] + a * cD[m] + b * cC[m])).groupby(tk[m]).mean().mean()


allm = np.ones(len(y1), bool)
best = min(((m17_ab(allm, a, b), a, b) for a in grid for b in grid))
print(f"оракул a, b (pool + a·cD1 + b·cC7): a {best[1]}, b {best[2]}, М17 {best[0]:.5f}")
add(k1, y1, 1, "оракул a,b (потолок)", pool + best[1] * cD + best[2] * cC, HH, "HH½")
d = pd.to_datetime(k1["date"])
half = (d <= np.sort(d.unique())[d.nunique() // 2]).to_numpy()
bh = [min(((m17_ab(m, a, b), a, b) for a in grid for b in grid))[1:] for m in (half, ~half)]
print("(б-П) a, b половин:", bh)
lf = np.where(half, pool + bh[1][0] * cD + bh[1][1] * cC, pool + bh[0][0] * cD + bh[0][1] * cC)
add(k1, y1, 1, "(б-П) a,b", lf, HH, "HH½")
st1, _ = C.pit_state_sigma(k1, y1, 1)
w = C.pit_weight(k1, y1, B0, LIN)[0]
add(k1, y1, 1, "PIT вес B0→LIN", (1 - w) * B0 + w * LIN, HH, "HH½")
ws = C.pit_weight_state(k1, y1, B0, LIN, st1)
add(k1, y1, 1, "PIT вес B0→LIN по состоянию σ", (1 - ws) * B0 + ws * LIN, HH, "HH½")
print("вес по состоянию (средний):", pd.Series(ws).groupby(st1).mean().round(3).to_dict())
xs = pd.read_parquet(ROOT / "data/regen/gl3v/U/T2S3/S1_h1_dev_s42.parquet", columns=["date", "ticker", "y", "F"])
xs["date"] = pd.to_datetime(xs["date"])
kk = k1[["date", "ticker"]].copy()
kk["date"] = pd.to_datetime(kk["date"])
m = kk.merge(xs, on=["date", "ticker"], how="left", validate="one_to_one")
okx = ~m["F"].isna().to_numpy()
print("HX1: строк с X_S1", okx.sum(), "из", len(okx), "; |y − y_S1| max", float(np.nanmax(np.abs(m["y"].to_numpy() - y1))))
X1 = np.where(okx, np.log(m["F"].to_numpy()), HH)
print("М17 X_S1 (как записан, без КЛ):", round(C.m17(k1, C.qlike(y1, X1)), 5), "mean ln(y/X)", round(float(np.mean(np.log(y1) - X1)), 3))
add(k1, y1, 1, "HX1 = (B0·LIN·X_S1)^⅓", (B0 + LIN + X1) / 3, HH, "HH½")
lf, ws_ = C.half_weights(k1, y1, HH, X1)
print("HH½→X_S1 оракул", ws_[2], "(б-П)", ws_[:2])
add(k1, y1, 1, "(б-П) HH½→X_S1", lf, HH, "HH½")
Xa = lev_ctrl(k1, X1, HH, 1.0)  # X_S1 с уровнем HH½ (скользящая разность 252 прошлых строк бумаги; без y)
add(k1, y1, 1, "HX1a = (B0·LIN·X_S1 с уровнем HH½)^⅓", (B0 + LIN + Xa) / 3, HH, "HH½")
add(k1, y1, 1, "√(HH½·X_S1 с уровнем HH½)", 0.5 * (HH + Xa), HH, "HH½")
for c_ in ("Δ",):
    gap = (pd.to_datetime(k1["tp"]) - pd.to_datetime(k1["date"])).dt.days.to_numpy()
    cl = np.where(gap == 1, 0, np.where(gap == 3, 1, 2))
    lcs, lca = C.pit_state_level(k1, y1, HH, cl, 1, kind="lmean", min_n=150)
    add(k1, y1, 1, "HH½ + праздничный класс (PIT, lmean)", HH + lcs - lca, HH, "HH½")
    clp = C.shift_sessions(k1, cl.astype(float), 252, fill=np.zeros(len(cl))).astype(int)
    lcs2, lca2 = C.pit_state_level(k1, y1, HH, clp, 1, kind="lmean", min_n=150)
    add(k1, y1, 1, "плацебо: класс сдвинут на 252", HH + lcs2 - lca2, HH, "HH½")

# ================= h5
P5 = C.as_ln(u5["series"]["F"])
F1_5, _ = to_key(k1, HH, k5, P5)
core1_5, _ = to_key(k1, pool, k5, P5)
corr1_5 = F1_5 - core1_5  # M10-поправка h1: ½(cD1 + cC7)
print("\n######## h5, база P5½")
print(C.HEAD)
F5c = (2 * P5 + F1_5) / 3
add(k5, y5, 5, "F5c = P5½^⅔·HH½^⅓", F5c, P5, "P5½")
add(k5, y5, 5, "F5c против того же уровня", F5c, lev_ctrl(k5, P5, F1_5, 1 / 3), "P5½+⅓уровень")
for g in (1 / 3, 0.5, 1.0):
    add(k5, y5, 5, f"P5½ + {g:.2f}·(M10-поправка h1)", P5 + g * corr1_5, P5, "P5½")
cp = C.shift_sessions(k5, corr1_5, 252, fill=np.zeros(len(corr1_5)))
add(k5, y5, 5, "плацебо: поправка h1 сдвинута на 252", P5 + 0.5 * cp, P5, "P5½")
add(k5, y5, 5, "P5½ + ½·поправка против того же уровня", P5 + 0.5 * corr1_5, lev_ctrl(k5, P5, P5 + corr1_5, 0.5), "P5½+½уровень поправки")
F5i = (2 * P5 + F1_5) / 3 + 0.5 * corr1_5 * 0
lf, ws_ = C.half_weights(k5, y5, P5, P5 + corr1_5)
print("P5½ → P5½+поправка: оракул", ws_[2], "(б-П)", ws_[:2])
add(k5, y5, 5, "(б-П) γ поправки h1", lf, P5, "P5½")
F0_5, L_5 = C.as_ln(u5["col"]["lf0"]), C.as_ln(u5["col"]["ll"])
tk5 = k5["ticker"].to_numpy()
d5 = pd.to_datetime(k5["date"])
half5 = (d5 <= np.sort(d5.unique())[d5.nunique() // 2]).to_numpy()
lf = P5.copy()
wts = {}
for t in np.unique(tk5):
    for hm, other in ((half5, ~half5), (~half5, half5)):
        mt = (tk5 == t) & other
        vals = [C.qlike(y5[mt], (1 - g) * F0_5[mt] + g * L_5[mt]).mean() for g in np.linspace(0, 1, 21)]
        gbest = np.linspace(0, 1, 21)[int(np.argmin(vals))]
        sel = (tk5 == t) & hm
        lf[sel] = (1 - gbest) * F0_5[sel] + gbest * L_5[sel]
        wts.setdefault(t, []).append(round(float(gbest), 2))
print("P5i: веса половин по бумаге (без сжатия):", wts)
add(k5, y5, 5, "P5i (б-П), вес по бумаге без сжатия", lf, P5, "P5½")
lfs = 0.5 * (lf + P5)
add(k5, y5, 5, "P5i (б-П), сжатие ½ к P5½", lfs, P5, "P5½")

# ================= h22
M22 = C.as_ln(u22["series"]["M22"])
p5_22, _ = to_key(k5, P5, k22, M22)
F5c_22, _ = to_key(k5, F5c, k22, M22)
print("\n######## h22, база M22")
print(C.HEAD)
HS = (2 * M22 + p5_22) / 3
add(k22, y22, 22, "HS22 = M22^⅔·P5½^⅓", HS, M22, "M22")
add(k22, y22, 22, "HS22 против того же уровня (HS22L)", HS, lev_ctrl(k22, M22, p5_22, 1 / 3), "HS22L")
add(k22, y22, 22, "HS22L против M22", lev_ctrl(k22, M22, p5_22, 1 / 3), M22, "M22")
f5p = C.shift_sessions(k22, p5_22, 252, fill=M22)
add(k22, y22, 22, "HS22p: P5½ сдвинут на 252", (2 * M22 + f5p) / 3, M22, "M22")
add(k22, y22, 22, "HS22 против HS22p", HS, (2 * M22 + f5p) / 3, "HS22p")
HSc = (2 * M22 + F5c_22) / 3
add(k22, y22, 22, "HS22c = M22^⅔·F5c^⅓ (каскад h1→h5→h22)", HSc, M22, "M22")
add(k22, y22, 22, "HS22c против HS22", HSc, HS, "HS22")
