"""G7 (п. 4, описательно): М17 full по зёрнам, вклад лет в разность с F2f (Σ вкладов = разность), DM к F2f (full и 2022–2025, NW, односторонний p),
без 2022, число бумаг лучше F2f. Ряды — мой воспроизведённый ансамбль (совпал с рядом автора побитно, G3). DM — по определению STAT/R11: D_t = Σ_i (q_b − q_c)/(17 n_i)
по датам, лаг h−1+⌈4(T/100)^{2/9}⌉, LRV Бартлетта (1/T), поправка HLN, Стьюдент T−1, одностороннее «кандидат лучше»."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/H1F")
import math

import numpy as np
import pandas as pd
from scipy import stats as sps

import pc

ens = pd.read_parquet(pc.SCR / "honest_ens_geo.parquet")
base = pc.f2f_base()
inp, _ = pc.inputs()
tp = inp[0][["date", "ticker", "tp"]]


def prep(df, name):
    d = pc.losses(df)[["date", "ticker", "year", "rv", "q"]].rename(columns={"q": name})
    return d


Lc, Lb = prep(ens, "c"), prep(base, "b")
L = Lb.merge(Lc[["date", "ticker", "c"]], on=["date", "ticker"], validate="one_to_one")
assert len(L) == len(Lb) == len(Lc) == 39488
L = L.merge(tp, on=["date", "ticker"], how="left", validate="one_to_one")
n = L.groupby("ticker")["c"].transform("size").to_numpy(float)
L["D"] = (L["b"] - L["c"]) / (17 * n)
mc, mb = L.groupby("ticker")["c"].mean().mean(), L.groupby("ticker")["b"].mean().mean()
print(f"М17 full: кандидат {mc:.6f}, F2f {mb:.6f}, разность (F2f − кандидат) {mb - mc:.6f}, эффект {100 * (1 - mc / mb):.3f} %")


def nw_dm(D, h=1):
    D = np.asarray(D, float)
    T = len(D)
    lag = h - 1 + math.ceil(4 * (T / 100.0) ** (2 / 9))
    xc = D - D.mean()
    v = float(xc @ xc) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(xc[k:] @ xc[:-k]) / T
    dm = D.mean() / math.sqrt(v / T)
    f = math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return {"T": T, "lag": lag, "dm_hln": dm * f, "p1": float(sps.t.sf(dm * f, T - 1)), "p1_normal_nohln": float(sps.norm.sf(dm))}


def m17_win(sub, col):
    t = sub.groupby("ticker")[col].mean()
    return float(t.mean()) if len(t) == 17 else float("nan")


# --- зёрна: каждое зерно ансамбля против парного зерна RG4f (F2f по зёрнам) и против F2f (геом. среднее)
print("\nпо зёрнам ансамбля (ряд ½ цепочка + ½ TR, K1p), М17 full:")
rows = []
for s in pc.SEEDS:
    e = pd.read_parquet(pc.SCR / f"honest_ens.s{s}.parquet")
    q = pc.m17(pc.losses(e))
    pth = pc.EXT / f"data/regen/gl3v/T3/T3c5.RG4f.full.h1.s{s}.parquet"
    b = pd.read_parquet(pth, filters=[("date", "<", pc._bound(pth, pc.FWD))])
    bq = pc.m17(pc.losses(b))
    rows.append((s, q, bq))
    print(f"  зерно {s}: ансамбль {q:.6f}; F2f того же зерна (RG4f) {bq:.6f}; эффект {100 * (1 - q / bq):+.3f} %; лучше своего парного зерна: {q < bq}")
print(f"  разброс М17 по зёрнам: {min(r[1] for r in rows):.6f} … {max(r[1] for r in rows):.6f}; все три ≤ 0,370: {all(r[1] <= 0.370 for r in rows)}")

# --- вклад лет
print("\nвклад лет в разность М17 (F2f − кандидат); Σ вкладов = разность:")
yc = L.groupby("year")["D"].sum()
tot = float(mb - mc)
for y, v in yc.items():
    sub = L[L["year"] == y]
    print(f"  {y}: вклад {v:+.6f} ({100 * v / tot:+6.1f} % разности); М17 года: кандидат {m17_win(sub, 'c'):.6f}, F2f {m17_win(sub, 'b'):.6f}, эффект года {100 * (1 - m17_win(sub, 'c') / m17_win(sub, 'b')):+.2f} %")
ident = abs(math.fsum(yc.to_numpy()) - tot)
print(f"  Σ вкладов {math.fsum(yc.to_numpy()):.12f} против разности {tot:.12f}: |Δ| = {ident:.2e}")

# --- DM
print("\nDM к F2f (кандидат лучше; NW + HLN, Стьюдент T−1):")
Dd = L.groupby("date")["D"].sum().sort_index()
r_full = nw_dm(Dd.to_numpy())
print(f"  full 2017–2025: T={r_full['T']}, лаг {r_full['lag']}, DM·HLN {r_full['dm_hln']:.3f}, p {r_full['p1']:.4g}  (STAT/FINAL_ZH1: для C12 по той же базе T=2325 — сверка формата)")
w = L[L["tp"] >= pd.Timestamp("2022-01-01")]
mw_c, mw_b = m17_win(w, "c"), m17_win(w, "b")
nw_ = w.groupby("ticker")["c"].transform("size").to_numpy(float)
Dw = ((w["b"] - w["c"]) / (17 * nw_)).groupby(w["date"]).sum().sort_index()
r_w = nw_dm(Dw.to_numpy())
print(f"  2022–2025 (t⁺ ≥ 01.01.2022, как R11): строк {len(w)}, T={r_w['T']}, лаг {r_w['lag']}, М17 кандидат {mw_c:.6f}, F2f {mw_b:.6f}, эффект {100 * (1 - mw_c / mw_b):+.2f} %, DM·HLN {r_w['dm_hln']:.3f}, p {r_w['p1']:.4g}")
w2 = L[L["year"] >= 2022]
nw2 = w2.groupby("ticker")["c"].transform("size").to_numpy(float)
Dw2 = ((w2["b"] - w2["c"]) / (17 * nw2)).groupby(w2["date"]).sum().sort_index()
r_w2 = nw_dm(Dw2.to_numpy())
print(f"  2022–2025 (дата ≥ 2022, без 17 строк конца 2021): T={r_w2['T']}, эффект {100 * (1 - m17_win(w2, 'c') / m17_win(w2, 'b')):+.2f} %, DM·HLN {r_w2['dm_hln']:.3f}, p {r_w2['p1']:.4g}")
x = L[L["year"] != 2022]
nx = x.groupby("ticker")["c"].transform("size").to_numpy(float)
Dx = ((x["b"] - x["c"]) / (17 * nx)).groupby(x["date"]).sum().sort_index()
r_x = nw_dm(Dx.to_numpy())
print(f"  без 2022 (full минус год 2022): М17 кандидат {m17_win(x, 'c'):.6f}, F2f {m17_win(x, 'b'):.6f}, эффект {100 * (1 - m17_win(x, 'c') / m17_win(x, 'b')):+.2f} %, DM·HLN {r_x['dm_hln']:.3f}, p {r_x['p1']:.4g}")
dev = L[L["tp"] <= pd.Timestamp("2021-12-31")]
print(f"  dev (t⁺ ≤ 31.12.2021): М17 кандидат {m17_win(dev, 'c'):.6f}, F2f {m17_win(dev, 'b'):.6f}, эффект {100 * (1 - m17_win(dev, 'c') / m17_win(dev, 'b')):+.2f} % (автор: 0,272853 / 0,278139)")

# --- бумаги
t = L.groupby("ticker")[["c", "b"]].mean()
better = (t["c"] < t["b"])
print(f"\nбумаг из 17 лучше F2f на full: {int(better.sum())}; хуже: {t.index[~better].tolist()}")
print((100 * (1 - t["c"] / t["b"])).round(2).sort_values().to_string())
for lbl, sub in (("2022–2025 (t⁺ ≥ 2022)", w),):
    tt = sub.groupby("ticker")[["c", "b"]].mean()
    print(f"бумаг лучше на {lbl}: {int((tt['c'] < tt['b']).sum())}")
# сверка моей DM-функции с закрытой функцией выпуска (stat.core.dm_from_d) на тех же рядах D_t
from models_v2.gl3v.stat import core as sc  # noqa: E402
for nm, D in (("full", Dd), ("2022–2025", Dw)):
    ref = sc.dm_from_d(D.to_numpy(), 1)
    mine = nw_dm(D.to_numpy())
    print(f"сверка DM с stat.core.dm_from_d ({nm}): моё {mine['dm_hln']:.9f} / p {mine['p1']:.9g}; выпуск {ref['dm_hln']:.9f} / p {ref['p1']:.9g}; |Δp| = {abs(mine['p1'] - ref['p1']):.1e}")
    ident = max(ident, 0.0 if abs(mine['p1'] - ref['p1']) < 1e-12 else 1.0)
print("\nG7", "OK" if ident <= 1e-12 else "FAIL")
sys.exit(0 if ident <= 1e-12 else 1)
