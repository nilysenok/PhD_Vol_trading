"""C13 a1: почему HAR-C h5 (КЛ1) и GRU h22 (КЛ1) лучше гибрида (F5c, HS22) — разрезы и разложение.

dev — t⁺ ≤ 2021 (окно выбора, потолок); W22 — t⁺ ≥ 2022, даты ≤ 2025 (только описание, не выбор, (127)). Только stdout.
Знак Δ: плюс — «соперник» (HAR-C, GRU) лучше гибрида, % от М17 гибрида.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import c13_common as K

PAIRS = {5: ("F5c", "HARC", ["P5", "F0", "L", "HHd", "GRU"]), 22: ("HS22", "GRU", ["M22", "X", "L", "P5d", "F5cd", "HARC5d", "HARC22", "LSTM"])}
hs = [int(a) for a in sys.argv[1:]] or [5, 22]
S = K.states(K.panel())


def m(k, L, msk):
    return K.m17(k, L, msk)


for h in hs:
    base, comp, others = PAIRS[h]
    k = K.attach(K.frame(h), S)
    W = K.windows(k)
    y = k["y"].to_numpy(float)
    Lb, Lc = K.qlike(y, k[base].to_numpy()), K.qlike(y, k[comp].to_numpy())
    yr = k["tp"].dt.year.to_numpy()
    print(f"\n===== h{h}: гибрид {base} против {comp} =====")
    for w in ("dev", "W22"):
        msk = W[w]
        r = K.dm(k[msk].reset_index(drop=True), Lc[msk], Lb[msk], h)
        print(f"[{w}] М17 {base} {m(k, Lb, msk):.5f}  {comp} {m(k, Lc, msk):.5f}  Δ {K.pct(m(k, Lc, msk), m(k, Lb, msk))} %  DM p {r['p']}  SE {r['se_pct']} %")

    print("\n-- 1. Годы (t⁺): М17 гибрида, соперника, компонент; Δ соперника %")
    cols = [base, comp] + others
    print("год | " + " | ".join(cols) + " | Δ %")
    for Y in range(2017, 2027):
        msk = (yr == Y) & W["full"]
        if msk.sum() == 0:
            continue
        vals = [m(k, K.qlike(y, k[c].to_numpy()), msk) for c in cols]
        print(f"{Y} | " + " | ".join(f"{v:.4f}" for v in vals) + f" | {K.pct(vals[1], vals[0])}")

    print("\n-- 2. Бумаги: Δ соперника % (dev / W22)")
    tk = k["ticker"].to_numpy()
    rows = []
    for t in np.unique(tk):
        out = [t]
        for w in ("dev", "W22"):
            msk = W[w] & (tk == t)
            out.append(K.pct(Lc[msk].mean(), Lb[msk].mean()))
        rows.append(out)
    dfp = pd.DataFrame(rows, columns=["ticker", "dev", "W22"]).sort_values("W22")
    print(dfp.to_string(index=False))
    print(f"соперник лучше: dev {int((dfp['dev'] > 0).sum())} из 17, W22 {int((dfp['W22'] > 0).sum())} из 17")

    print("\n-- 3. Режимы (PIT на d): М17 гибрида / соперника, Δ %, доля строк, вклад в разность сумм потерь %")
    reg = {
        "σ низкая (терциль 0)": k["sig3"].to_numpy() == 0, "σ средняя": k["sig3"].to_numpy() == 1, "σ высокая": k["sig3"].to_numpy() == 2,
        "рынок спокоен (mk_pct<0,5)": k["mk_pct"].to_numpy() < 0.5, "рынок 0,5–0,9": (k["mk_pct"].to_numpy() >= 0.5) & (k["mk_pct"].to_numpy() < 0.9),
        "рынок стресс (≥0,9)": k["mk_pct"].to_numpy() >= 0.9,
        "день-всплеск RV_d > 2·RV22": k["spike"].to_numpy() == 1,
        "доля скачков 22 > 0,3": k["jsh22"].to_numpy() > 0.3,
        "после роста цены 22 > +10 %": k["r22"].to_numpy() > 0.10, "после падения 22 < −10 %": k["r22"].to_numpy() < -0.10,
    }
    for w in ("dev", "W22"):
        msk0 = W[w]
        tot = (Lc[msk0] - Lb[msk0]).sum()
        print(f"[{w}] сумма разности потерь (соперник − гибрид) {tot:.1f}")
        for nm, r in reg.items():
            msk = msk0 & r
            if msk.sum() < 200:
                continue
            a, b = Lb[msk].mean(), Lc[msk].mean()
            print(f"   {nm:30s} строк {msk.sum() / msk0.sum():.3f}  {a:.4f} / {b:.4f}  Δ {K.pct(b, a):+.2f} %  вклад {100 * (Lc[msk] - Lb[msk]).sum() / tot:.1f} %")

    print("\n-- 4. Концентрация по датам: доля разности сумм потерь в худших для гибрида датах")
    for w in ("dev", "W22"):
        msk = W[w]
        d = pd.Series(Lb[msk] - Lc[msk]).groupby(k.loc[msk, "date"].to_numpy()).sum().sort_values(ascending=False)
        tot = d.sum()
        n = len(d)
        out = [f"топ {q} % дат: {100 * d.iloc[:max(1, int(n * q / 100))].sum() / tot:.0f} %" for q in (1, 5, 10)]
        print(f"[{w}] дат {n}, выигрыш соперника {tot:.1f}; " + "; ".join(out) + f"; топ-5 дат: {', '.join(str(x.date()) for x in d.index[:5])}")
        dmn = pd.Series(Lb[msk] - Lc[msk]).groupby(pd.to_datetime(k.loc[msk, "date"]).dt.to_period("M").to_numpy()).sum().sort_values(ascending=False)
        print(f"      месяцы: " + ", ".join(f"{p} {v:.1f}" for p, v in dmn.iloc[:6].items()) + f" | худшие для соперника: " + ", ".join(f"{p} {v:.1f}" for p, v in dmn.iloc[-3:].items()))

    print("\n-- 5. Разложение QLIKE в группах «бумага × год t⁺»: уровень = mean r − 1 − ln mean r; динамика = ln mean r − mean ln r (r = y/F)")
    grp = pd.Series(tk).astype(str) + "_" + pd.Series(yr).astype(str)
    for w in ("dev", "W22"):
        msk = W[w]
        print(f"[{w}] ряд | QLIKE | уровень | динамика | bias mean ln(y/F)")
        for c in [base, comp] + others[:4]:
            r = y[msk] / np.exp(k.loc[msk, c].to_numpy())
            g = pd.DataFrame({"g": grp[msk].to_numpy(), "t": tk[msk], "r": r, "lr": np.log(r)})
            a = g.groupby("g").agg(mr=("r", "mean"), mlr=("lr", "mean"), t=("t", "first"), n=("r", "size"))
            a["lev"] = a["mr"] - 1 - np.log(a["mr"])
            a["dyn"] = np.log(a["mr"]) - a["mlr"]
            # М17-свёртка: по бумаге взвешенно числом строк, затем среднее по бумагам
            tt = a.groupby("t").apply(lambda z: pd.Series({"lev": np.average(z["lev"], weights=z["n"]), "dyn": np.average(z["dyn"], weights=z["n"]),
                                                           "b": np.average(z["mlr"], weights=z["n"])})).mean()
            print(f"   {c:7s} | {m(k, K.qlike(y, k[c].to_numpy()), msk):.4f} | {tt['lev']:.4f} | {tt['dyn']:.4f} | {tt['b']:+.3f}")

    print("\n-- 6. Возврат к уровню: φ = cov(ln F − ℓ, x − ℓ)/var(x − ℓ), x = ln RV5, ℓ = ln RV250 (PIT); у цели — то же для ln y")
    xl = (k["lR5"] - k["lR250"]).to_numpy()
    for w in ("dev", "W22"):
        msk = W[w] & np.isfinite(xl)
        xx = xl[msk] - xl[msk].mean()
        def phi(v):
            vv = v[msk] - k.loc[msk, "lR250"].to_numpy()
            return float(np.sum(xx * (vv - vv.mean())) / np.sum(xx * xx))
        out = [f"цель {phi(np.log(y)):.3f}"] + [f"{c} {phi(k[c].to_numpy()):.3f}" for c in [base, comp] + others[:4]]
        print(f"[{w}] " + "; ".join(out))

    print("\n-- 7. Корреляции ошибки u = ln y − ln F (без среднего бумаги) с состояниями d")
    feats = {"долгая память lC66−lC22": (k["lC66"] - k["lC22"]).to_numpy(), "lC250−lC22": (k["lC250"] - k["lC22"]).to_numpy(),
             "доля скачков 22": k["jsh22"].to_numpy(), "скачок дня J/RV": k["jd"].to_numpy(), "C_d/RV_d (lC1−lR1)": (k["lC1"] - k["lR1"]).to_numpy(),
             "рынок mk_lC22 − свой lC22": (k["mk_lC22"] - k["lC22"]).to_numpy(), "рынок mk_lC5 − mk_lC22": (k["mk_lC5"] - k["mk_lC22"]).to_numpy(),
             "IMOEX lIM22": k["lIM22"].to_numpy(), "RVI": k["lRVI"].to_numpy(), "r22": k["r22"].to_numpy()}
    for w in ("dev", "W22"):
        msk = W[w]
        U = {}
        for c in [base, comp] + others[:4]:
            u = np.log(y) - k[c].to_numpy()
            U[c] = u - pd.Series(u).groupby(tk).transform("mean").to_numpy()
        print(f"[{w}] состояние | " + " | ".join(U))
        for nm, f in feats.items():
            ok = msk & np.isfinite(f)
            print(f"   {nm:28s} | " + " | ".join(f"{np.corrcoef(U[c][ok], f[ok])[0, 1]:+.3f}" for c in U))
        # доля общей по рынку компоненты ошибки
        sh = []
        for c in U:
            u = pd.Series(U[c][msk])
            dmn = u.groupby(k.loc[msk, "date"].to_numpy()).transform("mean")
            sh.append(f"{c} {dmn.var() / u.var():.3f}")
        print("   доля дисперсии ошибки, общей для бумаг дня (var дневного среднего / var u): " + "; ".join(sh))

    print("\n-- 8. Корреляции ошибок (без среднего бумаги), dev / W22")
    for w in ("dev", "W22"):
        msk = W[w]
        U = {}
        for c in [base, comp] + others:
            u = np.log(y[msk]) - k.loc[msk, c].to_numpy()
            U[c] = u - pd.Series(u).groupby(tk[msk]).transform("mean").to_numpy()
        print(f"[{w}]")
        print(pd.DataFrame(U).corr().round(3).to_string())
