"""G6: контроли и мутанты кандидата V1-A (ASY½) на dev h22 (потолок/просмотр (71)).

ASY½: ln F = ln M22 + ½·max(ℓ5, 0) + ⅓·min(ℓ5, 0), ℓ5 = ln(P5½_d / M22_d); без параметров; HS22 = случай κ₊ = ⅓.
Контроли (класс № 218 (е)):
- ASY½p — плацебо: ℓ5p = ln P5½ строки d − 252 сессий бумаги − ln M22_d (без переноса; первые 252 → ln HS22);
- ASY½L — тот же уровень: ln HS22 + (½ − ⅓)·m̄⁺_i(d), m̄⁺ — среднее max(ℓ5, 0) по 252 прошлым строкам бумаги (< d, мин. 60);
- ASY½s — симметричный с тем же средним весом: ln M22 + κ̄·ℓ5, κ̄ = ⅓ + (½ − ⅓)·доля(ℓ5 > 0) пула t⁺ < 1.1.Y (годовой PIT);
- к2 — 99 блочных перестановок ℓ5 (блок 22 строки внутри бумаги, seed 1…99), M22 не трогается.
Мутанты (должны менять ряд): P5½ строки d + 1; κ₊/κ₋ переставлены; сдвиг плацебо через np.roll.
"""
import sys

import numpy as np
import pandas as pd
import v0_common as V

f = V.frame()
y = f["y"].to_numpy()
tk = f["ticker"].to_numpy()
M, HS, P5 = (f[c].to_numpy() for c in ("M22", "HS22", "P5"))


def asy(m, p, kp=0.5, kn=1 / 3):
    l5 = p - m
    return m + kp * np.maximum(l5, 0) + kn * np.minimum(l5, 0)


A = asy(M, P5)
P5p = V.shift252(f, P5, fill=np.full(len(P5), np.nan))
Ap = np.where(np.isfinite(P5p), asy(M, P5p), HS)
pos = np.maximum(P5 - M, 0)
mbar = np.zeros(len(y))
for _, idx in f.groupby("ticker").indices.items():
    idx = np.asarray(idx)
    idx = idx[np.argsort(f["date"].to_numpy()[idx], kind="stable")]
    s = pd.Series(pos[idx]).shift(1).rolling(252, min_periods=60).mean().fillna(0.0).to_numpy()
    mbar[idx] = s
AL = HS + (0.5 - 1 / 3) * mbar
As = HS.copy()
dt, tp = f["date"].to_numpy(), f["tp"].to_numpy()
for Y in (2017, 2018, 2019, 2020, 2021):
    jan = np.datetime64(f"{Y}-01-01")
    pool, rows = tp < jan, (dt >= jan) & (dt < np.datetime64(f"{Y + 1}-01-01"))
    if pool.sum() < 1000:
        continue
    kb = 1 / 3 + (0.5 - 1 / 3) * float(np.mean((P5 - M)[pool] > 0))
    As[rows] = (M + kb * (P5 - M))[rows]

# LV-контроли (для ступени S1′ LV ≡ ASY½L): LVc — одна константа пула года для всех бумаг и дат; LVt — константа бумаги
LVc, LVt = HS.copy(), HS.copy()
for Y in (2018, 2019, 2020, 2021):
    jan = np.datetime64(f"{Y}-01-01")
    pool, rows = tp < jan, (dt >= jan) & (dt < np.datetime64(f"{Y + 1}-01-01"))
    LVc[rows] = HS[rows] + (0.5 - 1 / 3) * float(pos[pool].mean())
    for t in np.unique(tk):
        LVt[rows & (tk == t)] = HS[rows & (tk == t)] + (0.5 - 1 / 3) * float(pos[pool & (tk == t)].mean())
ser = {"ASY½": A, "ASY½p (плацебо 252)": Ap, "ASY½L (тот же уровень) = LV": AL, "ASY½s (симметричный)": As,
       "LVc (константа года)": LVc, "LVt (константа бумаги)": LVt}
print(V.HEAD)
for nm, v in ser.items():
    print(V.fmt(V.row(f, y, HS, v, 22, nm, "HS22")))
print("\nASY½ против контролей:")
for nm in list(ser)[1:4]:
    print(V.fmt(V.row(f, y, ser[nm], A, 22, "ASY½", nm)))
print("LV против своих контролей:")
for nm in ("LVc (константа года)", "LVt (константа бумаги)"):
    print(V.fmt(V.row(f, y, ser[nm], AL, 22, "LV", nm)))
print("ASY½ против M22:", V.fmt(V.row(f, y, M, A, 22, "ASY½", "M22")))

# к2
m_true = V.m17(f, V.qlike(y, A))
l5 = P5 - M
perm = []
for s in range(1, 100):
    rng = np.random.default_rng(s)
    lp = np.empty_like(l5)
    for _, idx in f.groupby("ticker").indices.items():
        idx = np.asarray(idx)
        idx = idx[np.argsort(dt[idx], kind="stable")]
        blocks = [idx[i:i + 22] for i in range(0, len(idx), 22)]
        order = rng.permutation(len(blocks))
        src = np.concatenate([blocks[j] for j in order])[: len(idx)]
        lp[idx] = l5[src]
    perm.append(V.m17(f, V.qlike(y, M + 0.5 * np.maximum(lp, 0) + np.minimum(lp, 0) / 3)))
perm = np.array(perm)
print(f"\nк2: М17 ASY½ {m_true:.5f}; перестановки мин/мед/макс {perm.min():.5f}/{np.median(perm):.5f}/{perm.max():.5f}; "
      f"p = {(1 + np.sum(perm <= m_true)) / 100:.2f}")

# мутанты
P5n = np.full(len(P5), np.nan)
for _, idx in f.groupby("ticker").indices.items():
    idx = np.asarray(idx)
    idx = idx[np.argsort(dt[idx], kind="stable")]
    P5n[idx[:-1]] = P5[idx[1:]]
ok = np.isfinite(P5n)
mut = {"P5½ строки d+1": np.where(ok, asy(M, P5n), A), "κ₊/κ₋ переставлены": asy(M, P5, 1 / 3, 0.5),
       "плацебо np.roll": asy(M, np.roll(P5, 252))}
for nm, v in mut.items():
    print(f"мутант «{nm}»: max|Δ ln F| {np.nanmax(np.abs(v - A)):.4f}; М17 {V.m17(f, V.qlike(y, v)):.5f} (честный {m_true:.5f})")
print("OK v4")
sys.exit(0)
