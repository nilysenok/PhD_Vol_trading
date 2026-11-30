"""C12, А7 (dev, потолок): HGT h1 — объявляемая форма (13 признаков HG + ℓ5 = ln P5½(d) − ln HH½(d)), контроли и упрощение.

- HGT — как А6 HGT-f; HGTp — ℓ5 сдвинут на 252 сессии бумаги без переноса (13 не тронуты);
- HGTL — «тот же уровень»: ℓ5 заменён PIT-средним ℓ5 бумаги за 252 прошлые строки (строки < d, минимум 60, иначе NaN):
  уровень разности горизонтов без её движения во времени;
- HGTMb — упрощение: 6 монотонных признаков (знаки А3) + ℓ5 без ограничения; (42) против HGT;
- к2-эскиз: ℓ5 переставлен блоками по 22 строки внутри бумаги (seed 0…4), М17 против HGT (справочно, 5 перестановок).
"""
import sys

import numpy as np
import pandas as pd

import a3_hyp as A
import a4_simp as S
import c12_common as K

E = A.E


def roll_mean_past(key, v, n=252, minp=60):
    out = np.full(len(v), np.nan)
    for _, idx in key.groupby("ticker").indices.items():
        idx = np.asarray(idx)
        idx = idx[np.argsort(key["date"].to_numpy()[idx], kind="stable")]
        s = pd.Series(np.asarray(v)[idx]).shift(1).rolling(n, min_periods=minp).mean()
        out[idx] = s.to_numpy()
    return out


def block_perm(key, v, seed, L=22):
    out = np.array(v, float, copy=True)
    rng = np.random.default_rng(seed)
    for _, idx in key.groupby("ticker").indices.items():
        idx = np.asarray(idx)
        idx = idx[np.argsort(key["date"].to_numpy()[idx], kind="stable")]
        bl = [idx[i:i + L] for i in range(0, len(idx), L)]
        order = rng.permutation(len(bl))
        src = np.concatenate([bl[j] for j in order])[:len(idx)]
        out[idx] = np.asarray(v)[src]
    return out


def main():
    h = 1
    key, s = K.frame(h)
    y = key["y"].to_numpy(float)
    m, _ = E.build_features(h, key[["date", "ticker", "tp", "y"]])
    X13 = m[A.HG13].to_numpy(float)
    H, HG = s["HH½"], s["F"]
    u = K.unit("T4C8H5.unit_h5_O.pkl")
    d5 = u["key"][["date", "ticker"]].assign(v=K.C.as_ln(u["series"]["P5½"]))
    p5 = key[["date", "ticker"]].merge(d5, on=["date", "ticker"], how="left", validate="one_to_one")["v"].to_numpy(float)
    l5 = p5 - H
    print(f"ℓ5: NaN {int(np.isnan(l5).sum())}; среднее {np.nanmean(l5):.4f}; sd {np.nanstd(l5):.4f}")
    oos = key["date"].dt.year.isin(E.YEARS).to_numpy()
    print("ряд | опора | М17 | Δ % к опоре | SE % | MDE % | p | лет лучше из 4 | R²_u | точка R по годам")
    eta, pts = E.walk(key, y, H, np.column_stack([X13, l5]), h, "gbm")
    E.line("HGT над HH½", "HH½", key, y, H, eta, oos, h, pts)
    rows = {"HGTp": K.shift_sessions(key, l5), "HGTL": roll_mean_past(key, l5)}
    ctl = {}
    for nm, v in rows.items():
        e2, p2 = E.walk(key, y, H, np.column_stack([X13, v]), h, "gbm")
        E.line(f"{nm} над HH½", "HH½", key, y, H, e2, oos, h, p2)
        ctl[nm] = e2
    print("\n### весь dev (2017 — опора HH½), строки R1")
    print(K.HEAD)
    print(K.fmt(K.row(key, y, HG, eta, h, "HGT", "HG")))
    for nm, e2 in ctl.items():
        print(K.fmt(K.row(key, y, e2, eta, h, "HGT", nm)))
        print(K.fmt(K.row(key, y, HG, e2, h, nm, "HG")))
    print(K.fmt(K.row(key, y, H, eta, h, "HGT", "HH½")))
    pb = E.GBM_P | {"monotone_constraints": [A.MONO[c] for c in A.HGMB] + [0]}
    eb, _ = A.walk_p(key, y, H, np.column_stack([m[A.HGMB].to_numpy(float), l5]), h, pb)
    print("\n### упрощение (42)")
    S.simp(key, y, eta, eb, h, "HGTMb", "HGT")
    S.simp(key, y, HG, eb, h, "HGTMb", "HG")
    print("\n### к2-эскиз: ℓ5 переставлен блоками по 22 внутри бумаги (5 перестановок)")
    mm = []
    for sd in range(5):
        e3, _ = E.walk(key, y, H, np.column_stack([X13, block_perm(key, l5, sd)]), h, "gbm")
        mm.append(K.m17(key, K.qlike(y, e3)))
    print(f"М17 перестановок: {[round(v, 5) for v in mm]}; HGT {K.m17(key, K.qlike(y, eta)):.5f}; не хуже HGT: {sum(v <= K.m17(key, K.qlike(y, eta)) for v in mm)} из 5")
    print("OK a7")


if __name__ == "__main__":
    sys.exit(main())
