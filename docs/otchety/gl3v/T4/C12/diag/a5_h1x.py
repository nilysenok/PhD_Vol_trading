"""C12, А5 (dev, потолок): h1 — расширения входов деревьев HG компонентами R9 и структурой горизонтов.

HGX — 13 признаков HG + ℓ_X = ln X[S5.S1] − ln HH½ и ℓ_L = ln L[F2f] − ln HH½ (каналы как признаки деревьев, а не члены пула);
HGT — 13 признаков HG + разности ln P5½(d) − ln HH½ и ln M22(d) − ln HH½ (гибриды h5, h22 C8, выпущенные в день d;
у последних дат без выпуска — NaN, LightGBM ведёт их своей веткой); плацебо — все входы сдвинуты на 252.
Опора HH½, мини-R `e1_resid.walk`, весь dev (2017 — опора) и сравнение с HG.
"""
import sys

import numpy as np

import c12_common as K

sys.path.insert(0, str(K.ROOT / "docs/otchety/gl3v/T4/C10/diag"))
import e1_resid as E  # noqa: E402

HG13 = ["r1", "r5", "r22", "rn1", "rn5", "rn22", "vol22", "vol250", "neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew"]


def soft(name, col, key):
    u = K.unit(name)
    d = u["key"][["date", "ticker"]].copy()
    d["v"] = K.C.as_ln(u["series"][col])
    return key[["date", "ticker"]].merge(d, on=["date", "ticker"], how="left", validate="one_to_one")["v"].to_numpy(float)


def main():
    h = 1
    key, s = K.frame(h)
    y = key["y"].to_numpy(float)
    m, _ = E.build_features(h, key[["date", "ticker", "tp", "y"]])
    X13 = m[HG13].to_numpy(float)
    H = s["HH½"]
    xs = K.r9("X1.S5S1", key)["lf"]
    p5, m22 = soft("T4C8H5.unit_h5_O.pkl", "P5½", key), soft("T4C8H22.unit_h22_O.pkl", "M22", key)
    print(f"NaN: P5½(d) {int(np.isnan(p5).sum())}, M22(d) {int(np.isnan(m22).sum())} из {len(key)}")
    oos = key["date"].dt.year.isin(E.YEARS).to_numpy()
    print("ряд | опора | М17 | Δ % к опоре | SE % | MDE % | p | лет лучше из 4 | R²_u | точка R по годам")
    for nm, X in (("HGX", np.column_stack([X13, xs - H, s["L"] - H])), ("HGT", np.column_stack([X13, p5 - H, m22 - H]))):
        eta, pts = E.walk(key, y, H, X, h, "gbm")
        E.line(f"{nm} над HH½", "HH½", key, y, H, eta, oos, h, pts)
        Xp = np.column_stack([K.shift_sessions(key, X[:, j]) for j in range(X.shape[1])])
        etp, ptp = E.walk(key, y, H, Xp, h, "gbm")
        E.line(f"{nm}, плацебо 252 над HH½", "HH½", key, y, H, etp, oos, h, ptp)
        print("   к HG: " + K.fmt(K.row(key, y, s["F"], eta, h, nm, "HG")))
    print("OK a5")


if __name__ == "__main__":
    sys.exit(main())
