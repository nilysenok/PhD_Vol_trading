"""C9 диагностика h22 (arhitektor, Р7-ARH9, (71)); только dev, только сохранённые ряды; stdout.
База сравнения — M22 (F цикла 8). Ряды: L, X (C8), HAR-C22 (F⁰₂₂, C8), HAR-J FINAL KL0 (C5), HAR-J + KL1 (KAL),
GRU + KL1 (KAL), ZY/ZYpool/CL (C6), F5 = гибрид h5 P5½ (C8, по ключу date, ticker).
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C9/diag/d1_h22.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c9_common as C  # noqa: E402

u8 = C.unit("T4C8H22.unit_h22_O.pkl")
k = u8["key"]
y = k["y"].to_numpy()
u5 = C.unit("T4C5H22.unit_h22_O.pkl")
u6 = C.unit("T4C6H22.unit_h22_O.pkl")
for u in (u5, u6):
    assert u["key"][["date", "ticker", "tp"]].equals(k[["date", "ticker", "tp"]])
s = {
    "M22": C.as_ln(u8["series"]["M22"]),
    "L": C.as_ln(u8["col"]["ll"]),
    "X": C.as_ln(u8["col"]["lx"]),
    "HC22": C.as_ln(u8["col"]["lf0"]),
    "HJ0": C.as_ln(u5["series"]["H"]),
    "HJ1": C.kal("HARJ", "KL1", 22, k),
    "GRU1": C.kal("GRU", "KL1", 22, k),
    "ZY": C.as_ln(u6["series"]["ZY"]),
    "ZYpool": C.as_ln(u6["series"]["ZYpool"]),
}
u85 = C.unit("T4C8H5.unit_h5_O.pkl")
k5 = u85["key"]
f5 = pd.DataFrame({"date": k5["date"], "ticker": k5["ticker"], "f5": C.as_ln(u85["series"]["F"])})
m = k[["date", "ticker"]].merge(f5, on=["date", "ticker"], how="left", validate="one_to_one")
assert not m["f5"].isna().any()
s["F5"] = m["f5"].to_numpy()

print("М17 dev рядов:", {n: round(C.m17(k, C.qlike(y, v)), 5) for n, v in s.items()})
ly = np.log(y)
U = pd.DataFrame({n: ly - s[n] for n in ("M22", "L", "X", "HJ1", "HC22", "GRU1", "F5", "ZY")})
print("mean ln(y/F):", U.mean().round(3).to_dict())
print("sd ln(y/F):", U.std().round(3).to_dict())
print("corr ошибок (пул):\n", U.corr().round(3).to_string())

print("\n" + C.HEAD)
base = s["M22"]
rows = []


def add(name, lf, b=base, bn="M22"):
    r = C.row(k, y, b, lf, 22, name, bn)
    rows.append(r)
    print(C.fmt(r))


for n in ("HJ1", "HJ0", "HC22", "GRU1", "ZY", "ZYpool", "F5"):
    add(n, s[n])
# пулы без параметров
add("√(M22·HJ1)", 0.5 * (s["M22"] + s["HJ1"]))
add("(X·L·HJ1)^⅓", (s["X"] + s["L"] + s["HJ1"]) / 3)
add("√(M22·HC22)", 0.5 * (s["M22"] + s["HC22"]))
add("√(M22·GRU1)", 0.5 * (s["M22"] + s["GRU1"]))
add("√(M22·ZY)", 0.5 * (s["M22"] + s["ZY"]))
add("√(M22·F5)", 0.5 * (s["M22"] + s["F5"]))
# плацебо уровня: второй ряд сдвинут на 252 сессии бумаги (уровень и распределение сохранены, привязка ко времени разрушена)
hj1p = C.shift_sessions(k, s["HJ1"], 252, fill=s["M22"])
add("√(M22·HJ1₋₂₅₂) плацебо", 0.5 * (s["M22"] + hj1p))
f5p = C.shift_sessions(k, s["F5"], 252, fill=s["M22"])
add("√(M22·F5₋₂₅₂) плацебо", 0.5 * (s["M22"] + f5p))
# контроль уровня: тот же уровень, что у HJ1, но без его динамики: M22·exp(PIT-среднее ln(HJ1/M22) по бумаге, 252 прошлых дат)
dlt = pd.Series(s["HJ1"] - s["M22"])
lev = dlt.groupby(k["ticker"].to_numpy()).transform(lambda v: v.shift(1).rolling(252, min_periods=60).mean()).fillna(0).to_numpy()
add("M22 + уровень(HJ1−M22) PIT", s["M22"] + lev)
add("√(M22·HJ1) против того же уровня", 0.5 * (s["M22"] + s["HJ1"]), s["M22"] + 0.5 * lev, "M22+½уровень")

print("\n--- уровень по состоянию (PIT, помесячно, панель, пул t⁺ < D): M22·c_s")
st, lrv = C.pit_state_sigma(k, y, 22)
print("доли состояний σ:", np.bincount(st) / len(st))
for kind in ("arith", "logn"):
    lcs, lca = C.pit_state_level(k, y, s["M22"], st, 22, kind=kind)
    add(f"M22·c_all [{kind}]", s["M22"] + lca)
    add(f"M22·c_σ [{kind}]", s["M22"] + lcs)
    add(f"M22·c_σ/c_all [{kind}]", s["M22"] + lcs - lca)
    add(f"c_σ против c_all [{kind}]", s["M22"] + lcs, s["M22"] + lca, "M22·c_all")
# состояние — терциль относительного уровня прогноза (ln M22 − скользящая медиана своей бумаги), пороги PIT по панели
z = pd.Series(s["M22"]).groupby(k["ticker"].to_numpy()).transform(lambda v: v - v.shift(1).rolling(252, min_periods=120).median()).to_numpy()
stz = np.ones(len(z), int)
per = pd.to_datetime(k["date"]).dt.to_period("M").to_numpy()
dts = pd.to_datetime(k["date"]).to_numpy()
for P in sorted(set(per)):
    past = z[(dts < np.datetime64(P.start_time)) & ~np.isnan(z)]
    if len(past) < 2000:
        continue
    q1, q2 = np.quantile(past, [1 / 3, 2 / 3])
    rr = (per == P) & ~np.isnan(z)
    stz[rr] = np.where(z[rr] <= q1, 0, np.where(z[rr] > q2, 2, 1))
lcs, lca = C.pit_state_level(k, y, s["M22"], stz, 22, kind="arith")
add("M22·c_z [arith]", s["M22"] + lcs)
add("c_z против c_all [arith]", s["M22"] + lcs, s["M22"] + lca, "M22·c_all")
# то же над пулом √(M22·HJ1)
p2 = 0.5 * (s["M22"] + s["HJ1"])
lcs2, lca2 = C.pit_state_level(k, y, p2, st, 22, kind="arith")
add("√(M22·HJ1)·c_σ [arith]", p2 + lcs2)
add("√(M22·HJ1)·c_all [arith]", p2 + lca2)

print("\n--- структура по горизонту: M22 ↔ F5 (вес w на F5), оракул, (б-П), PIT-вес помесячно")
lf, (w1, w2, wa) = C.half_weights(k, y, s["M22"], s["F5"])
print(f"оракул w {wa}; (б-П) w половин {w1} / {w2}")
add("(б-П) M22→F5", lf)
w, hist = C.pit_weight(k, y, s["M22"], s["F5"])
print("PIT-вес по годам:", pd.Series(w).groupby(pd.to_datetime(k["date"]).dt.year.to_numpy()).mean().round(3).to_dict())
add("PIT-вес M22→F5", (1 - w) * s["M22"] + w * s["F5"])
wp, _ = C.pit_weight(k, y, s["M22"], f5p)
add("PIT-вес M22→F5₋₂₅₂ плацебо", (1 - wp) * s["M22"] + wp * f5p)
add("√(M22·F5) против PIT-плацебо", 0.5 * (s["M22"] + s["F5"]), (1 - wp) * s["M22"] + wp * f5p, "PIT-плацебо")
add("(X·L·F5)^⅓", (s["X"] + s["L"] + s["F5"]) / 3)
add("(M22·F5·HJ1)^⅓", (s["M22"] + s["F5"] + s["HJ1"]) / 3)
add("(M22·F5·HC22)^⅓", (s["M22"] + s["F5"] + s["HC22"]) / 3)
add("(M22·F5)½ против M22·F5-уровня", 0.5 * (s["M22"] + s["F5"]),
    s["M22"] + 0.5 * pd.Series(s["F5"] - s["M22"]).groupby(k["ticker"].to_numpy()).transform(
        lambda v: v.shift(1).rolling(252, min_periods=60).mean()).fillna(0).to_numpy(), "M22+½уровень(F5−M22)")
# h1-гибрид HH½ (прогноз RV_{d+1}) как ещё более быстрый компонент
u81 = C.unit("T4C8H1.unit_h1_O.pkl")
k1 = u81["key"]
f1 = pd.DataFrame({"date": k1["date"], "ticker": k1["ticker"], "f1": C.as_ln(u81["series"]["F"])})
mm = k[["date", "ticker"]].merge(f1, on=["date", "ticker"], how="left", validate="one_to_one")
ok = ~mm["f1"].isna().to_numpy()
print("строк h22 с h1-прогнозом:", ok.sum(), "из", len(ok))
s["F1"] = np.where(ok, mm["f1"].to_numpy(), s["F5"])
add("√(M22·F1)", 0.5 * (s["M22"] + s["F1"]))
add("(M22·F5·F1)^⅓", (s["M22"] + s["F5"] + s["F1"]) / 3)
yrs = pd.to_datetime(k["date"]).dt.year.to_numpy()
print("PIT-вес по месяцам (первые/последние):", hist[12:16], hist[-4:])

print("\n--- средний ln(y/F) по годам (смещение уровня)")
yr = pd.to_datetime(k["date"]).dt.year
print(U.groupby(yr.to_numpy()).mean().round(3).to_string())
print("\n--- доля потерь M22 в 2020 году и в 2020-02/03")
q = C.qlike(y, s["M22"])
ym = pd.to_datetime(k["date"]).dt.to_period("M").astype(str).to_numpy()
print("2020:", round(q[yr.to_numpy() == 2020].sum() / q.sum(), 3), "2020-01..03:", round(q[np.isin(ym, ["2020-01", "2020-02", "2020-03"])].sum() / q.sum(), 3))
