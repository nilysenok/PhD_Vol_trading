"""G5: потолки гипотез угла V1 на dev h22 (просмотр (71); годовой проход PIT, пул t⁺ < 1.1.Y, 2017 = база HS22).

TS0  — η = ln M22 + κ·ℓ5, κ ∈ [0, 1] по QLIKE (обучаемый вес HS22; HS22 — κ ≡ ⅓);
ASY  — η = ln M22 + κ₊·max(ℓ5, 0) + κ₋·min(ℓ5, 0) (асимметричное согласование h5 → h22 под асимметрию QLIKE);
ASY1 — ASY + те же члены для ℓ1 = ln(HH½/M22) (согласование h1 → h22);
ASYr — ASY с робастной QLIKE (обрезка y/F по Q₀,₉₉ пула);
TS1  — постоянная выпуклая смесь ln {M22, P5½, HH½, HAR-J КЛ1} (softmax), QLIKE;
TS1m — то же, веса МНК в логарифмах (сумма 1) + уровень c = ln mean min(y/F, Q₀,₉₉) — абляция «обучение по QLIKE»;
TSg  — смесь {M22, P5½, HAR-J КЛ1} с весами от состояния дня d (ℓ5, ln RV_d − ln RV^m, ln RV^m − ln RV^y, vov, доля
       скачков; стандартизация по пулу), L2 1e-3 — «ядро + обучаемая поправка доверия»;
TSG  — TS1 + GRU КЛ1 (GRU как вход);
CJ   — η = ln HS22 + b·voṽ, b ∈ [0, 1] (условная поправка Йенсена: страховка при высокой изменчивости σ, без свободного члена).
Справочно: √(HS22·GRU), P5½, HAR-J КЛ1 (ядро с поправкой Йенсена), K = HAR-J КЛ0.
"""
import sys

import numpy as np
import pandas as pd
import v0_common as V
import v3_fit as F

f = V.frame()
y = f["y"].to_numpy()
tk = f["ticker"].to_numpy()
M, HS, P5, H1, LK1, GRU = (f[c].to_numpy() for c in ("M22", "HS22", "P5", "H1", "lk1", "gru"))
l5, l1 = P5 - M, H1 - M
S = np.column_stack([l5, f["lrv0"] - f["lrvm"], f["lrvm"] - f["lrvy"], f["vov"], f["js"]])


def lin_maker(off, Z, bounds, cap_q=None):
    def make(pool, rows):
        cap = None
        if cap_q is not None:
            cap = float(np.quantile(y[pool] / np.exp(off[pool]), cap_q))
        th = F.fit_lin(y[pool], off[pool], Z[pool], tk[pool], bounds=bounds, cap=cap)
        return off[rows] + Z[rows] @ th, np.round(th, 3)
    return make


def gate_maker(Lc, Xraw=None, lam=1e-3):
    def make(pool, rows):
        X = np.ones((len(y), 1)) if Xraw is None else np.column_stack([np.ones(len(y)), F.stdz(Xraw, pool)])
        A = F.fit_gate(y[pool], Lc[pool], X[pool], tk[pool], lam=lam)
        eta, wk = F.gate_eta(Lc[rows], X[rows], A)
        return eta, np.round(wk.mean(0), 3)
    return make


def mse_maker(Lc):
    def make(pool, rows):
        ly = np.log(y[pool])
        D = Lc[pool, 1:] - Lc[pool, :1]
        b = np.linalg.lstsq(D, ly - Lc[pool, 0], rcond=None)[0]
        wv = np.concatenate([[1 - b.sum()], b])
        lf = Lc @ wv
        r = y[pool] / np.exp(lf[pool])
        c = float(np.log(np.mean(np.minimum(r, np.quantile(r, 0.99)))))
        return lf[rows] + c, np.round(np.append(wv, c), 3)
    return make


pos, neg = np.maximum(l5, 0), np.minimum(l5, 0)
vov = f["vov"].to_numpy()
cand = {
    "TS0": lin_maker(M, l5[:, None], [(0, 1)]),
    "ASY": lin_maker(M, np.column_stack([pos, neg]), [(0, 1), (0, 1)]),
    "ASY1": lin_maker(M, np.column_stack([pos, neg, np.maximum(l1, 0), np.minimum(l1, 0)]), [(0, 1)] * 4),
    "ASYr": lin_maker(M, np.column_stack([pos, neg]), [(0, 1), (0, 1)], cap_q=0.99),
    "TS1": gate_maker(np.column_stack([M, P5, H1, LK1])),
    "TS1m": mse_maker(np.column_stack([M, P5, H1, LK1])),
    "TSg": gate_maker(np.column_stack([M, P5, LK1]), S),
    "TSG": gate_maker(np.column_stack([M, P5, H1, LK1, GRU])),
}


def cj_make(pool, rows):
    z = F.stdz(vov[:, None], pool)
    th = F.fit_lin(y[pool], HS[pool], z[pool], tk[pool], bounds=[(0, 1)])
    return HS[rows] + z[rows] @ th, np.round(th, 3)


cand["CJ"] = cj_make
ser = {}
for nm, mk in cand.items():
    print(f"## {nm}")
    ser[nm], _ = F.walk(f, y, HS, mk, verbose=True)
ser["√(HS22·GRU)"] = 0.5 * (HS + GRU)
ser["P5½"], ser["HAR-J КЛ1"], ser["M22"] = P5, LK1, M

act = (f["year"] >= 2018).to_numpy()
fa = f[act].reset_index(drop=True)
print("\n## Против HS22, dev 2017–2021 (2017 ≡ HS22) и окно активности 2018–2021")
print(V.HEAD)
res = []
for nm, v in ser.items():
    r = V.row(f, y, HS, v, 22, nm, "HS22")
    ra = V.row(fa, y[act], HS[act], v[act], 22, nm + " [2018–21]", "HS22")
    print(V.fmt(r))
    print(V.fmt(ra))
    r1 = dict(a=r["adv_pct"] >= 0.5, b=(r["years_better"] >= 3) and (r["worst"] >= -5), c=r["tickers"] >= 10, d=r["p"] < 0.10)
    res.append((nm, r["m17"], r["adv_pct"], r["p"], r["se_pct"], r["mde_pct"], r1))
print("\n## Сводка (R1 (а)–(г) приблизительно, (д), (е) не считались)")
for nm, m, a, p, se, mde, r1 in res:
    pw = float(__import__("scipy.stats", fromlist=["norm"]).norm.cdf(a / se - 1.2816)) if se > 0 else float("nan")
    print(f"{nm:14s} М17 {m:.5f} Δ {a:+.2f} % p {p:.4f} SE {se:.2f} MDE {mde:.2f} мощность в точке {pw:.2f} R1 {r1}")
print("\n## Против M22 (база C8), dev")
for nm in ("TS0", "ASY", "ASY1", "TS1", "TSg"):
    print(V.fmt(V.row(f, y, M, ser[nm], 22, nm, "M22")))
print("\n## Корреляции ошибок ln(y/F) (dev)")
E = pd.DataFrame({k: np.log(y) - ser[k] for k in ("M22", "P5½", "HAR-J КЛ1", "ASY", "TS1")} | {"HS22": np.log(y) - HS, "GRU": np.log(y) - GRU})
print(E.corr().round(3).to_string())
print("OK v3")
sys.exit(0)
