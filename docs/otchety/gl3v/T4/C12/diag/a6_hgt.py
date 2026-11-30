"""C12, А6 (dev, потолок): деревья над гибридом со структурой горизонтов как входом (HGT) — варианты и контроли.

h1 (опора HH½, 13 признаков HG + разности ln F_k(d) − ln HH½ для рядов k других горизонтов, выпущенных в день d):
  a — P5½(d), M22(d) (каналы h5, h22 C8; = А5 HGT);  b — HAR-C h5 КЛ1 F⁰(d), HAR-J h22 J1b(d) (эконометрические, R9);
  c — L h5 R2(d), L h22 F3(d) (ML);  d — F5c(d), HS22(d) (действующие F h5, h22);  e — только M22(d);  f — только P5½(d);
  контроль (е) вариантов: только новые входы сдвинуты на 252 сессии бумаги без переноса (13 признаков HG не тронуты) — «Tp»;
  справочно: деревья только на 2 входах структуры, без 13 признаков HG — «T-only».
h5 (опора F5c): T-only и 13 + T со входами ln M22(d) − ln F5c, ln HH½(d) − ln F5c.
h22 (опора HS22): T-only и 13 + T со входами ln P5½(d) − ln HS22, ln HH½(d) − ln HS22.
Ряды других горизонтов дня d — значения прогнозов из dev-единиц (цели не читаются); у дат, где ряда нет (t⁺ ряда за dev), — NaN.
"""
import sys
import time

import numpy as np
import pandas as pd

import c12_common as K

sys.path.insert(0, str(K.ROOT / "docs/otchety/gl3v/T4/C10/diag"))
import e1_resid as E  # noqa: E402

HG13 = ["r1", "r5", "r22", "rn1", "rn5", "rn22", "vol22", "vol250", "neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew"]


def soft_unit(name, col, key):
    u = K.unit(name)
    d = u["key"][["date", "ticker"]].copy()
    d["v"] = K.C.as_ln(u["series"][col])
    return key[["date", "ticker"]].merge(d, on=["date", "ticker"], how="left", validate="one_to_one")["v"].to_numpy(float)


def soft_tab(tab, key):
    return key[["date", "ticker"]].merge(tab, on=["date", "ticker"], how="left", validate="one_to_one")["v"].to_numpy(float)


def c7(h, col):
    f = K.c7in.frame(h, "dev")
    f["date"] = pd.to_datetime(f["date"])
    return f[["date", "ticker"]].assign(v=f[col].to_numpy(float)), f


def r9_tab(sid, h):
    _, f = c7(h, "lk")
    k = f[["date", "ticker", "tp", "y"]].reset_index(drop=True)
    return k[["date", "ticker"]].assign(v=K.r9(sid, k)["lf"])


def run(key, y, off, Xb, T, h, nm, on, oos, ref=None, refn=None):
    X = np.column_stack([Xb, T]) if Xb is not None else T
    eta, pts = E.walk(key, y, off, X, h, "gbm")
    E.line(f"{nm} над {on}", on, key, y, off, eta, oos, h, pts)
    Tp = np.column_stack([K.shift_sessions(key, T[:, j]) for j in range(T.shape[1])])
    Xp = np.column_stack([Xb, Tp]) if Xb is not None else Tp
    etp, ptp = E.walk(key, y, off, Xp, h, "gbm")
    E.line(f"{nm}, Tp (сдвиг 252 только входов структуры) над {on}", on, key, y, off, etp, oos, h, ptp)
    print("   весь dev к опоре: " + K.fmt(K.row(key, y, off, eta, h, nm, on)))
    print("   весь dev к Tp:    " + K.fmt(K.row(key, y, etp, eta, h, nm, f"{nm}Tp")))
    if ref is not None:
        print(f"   весь dev к {refn}:    " + K.fmt(K.row(key, y, ref, eta, h, nm, refn)))
    return eta, etp


def main(hs=(1, 5, 22)):
    t0 = time.time()
    for h in hs:
        key, s = K.frame(h)
        y = key["y"].to_numpy(float)
        m, _ = E.build_features(h, key[["date", "ticker", "tp", "y"]])
        X13 = m[HG13].to_numpy(float)
        oos = key["date"].dt.year.isin(E.YEARS).to_numpy()
        print(f"\n## h = {h}\nряд | опора | М17 | Δ % к опоре | SE % | MDE % | p | лет лучше из 4 | R²_u | точка R по годам")
        if h == 1:
            H = s["HH½"]
            p5 = soft_unit("T4C8H5.unit_h5_O.pkl", "P5½", key)
            m22 = soft_unit("T4C8H22.unit_h22_O.pkl", "M22", key)
            f5 = soft_unit("T4C9H5.unit_h5_O.pkl", "F5c", key)
            hs22 = soft_unit("T4C9H22.unit_h22_O.pkl", "HS22", key)
            c5 = soft_tab(c7(5, "lk")[0], key)
            l5 = soft_tab(c7(5, "ll")[0], key)
            l22 = soft_tab(c7(22, "ll")[0], key)
            j22 = soft_tab(r9_tab("J22.J1b", 22), key)
            var = {"HGT-a (P5½, M22)": [p5, m22], "HGT-b (HAR-C h5, J1b h22)": [c5, j22], "HGT-c (L h5, L h22)": [l5, l22],
                   "HGT-d (F5c, HS22)": [f5, hs22], "HGT-e (M22)": [m22], "HGT-f (P5½)": [p5]}
            for nm, cols in var.items():
                T = np.column_stack([c - H for c in cols])
                run(key, y, H, X13, T, h, nm, "HH½", oos, s["F"], "HG")
            T = np.column_stack([p5 - H, m22 - H])
            run(key, y, H, None, T, h, "T-only (P5½, M22)", "HH½", oos, s["F"], "HG")
        elif h == 5:
            F = s["F"]
            m22 = soft_unit("T4C8H22.unit_h22_O.pkl", "M22", key)
            hh = soft_unit("T4C8H1.unit_h1_O.pkl", "HH½", key)
            T = np.column_stack([m22 - F, hh - F])
            run(key, y, F, None, T, h, "T-only (M22, HH½)", "F5c", oos)
            run(key, y, F, X13, T, h, "13 + T (M22, HH½)", "F5c", oos)
        else:
            F = s["F"]
            p5 = soft_unit("T4C8H5.unit_h5_O.pkl", "P5½", key)
            hh = soft_unit("T4C8H1.unit_h1_O.pkl", "HH½", key)
            T = np.column_stack([p5 - F, hh - F])
            run(key, y, F, None, T, h, "T-only (P5½, HH½)", "HS22", oos)
            run(key, y, F, X13, T, h, "13 + T (P5½, HH½)", "HS22", oos)
        print(f"[{time.time() - t0:.0f} с]")
    print("OK a6")


if __name__ == "__main__":
    sys.exit(main(tuple(int(a) for a in sys.argv[1:]) or (1, 5, 22)))
