"""C12, А2 (dev, потолок): бустинг HG-типа над действующими F горизонтов 5 и 22 (и сверка HG h1).

HG-тип = как ступень HG C10 h1 (`T4/C10/C10_CARD_h1.md`): LightGBM gamma (QLIKE), init_score = ln F опоры, 13 признаков дня d
(G4 рычаг r1, r5, r22, rn1, rn5, rn22; G5 объём vol22, vol250; G2 состав дня neg_sh, morn_sh, even_sh, bv_rv, rskew),
деревьев ∈ {50, 100, 200, 400} против 0 под мини-R (3 блока, эмбарго h по t⁺, 2 из 3), переоценка раз в год (пул t⁺ < 1.1.Y),
2017 — опора. Функции — `T4/C10/diag/e1_resid.py` (build_features, walk) без изменений.
Это НЕ то же, что «ALL GBM −1,88 %» C10 (Е1 над F5c): там деревья брали все группы G1–G13 (≈ 60 признаков).
Варианты: 13 признаков (HG5 / HG22); то же, плацебо 252; 13 + G13 (разности ln F других горизонтов дня d к опоре; справочно).
Строки вне выборки 2018–2021 (как Е1); М17 опоры на тех же строках.
"""
import sys
import time

import numpy as np

import c12_common as K

sys.path.insert(0, str(K.ROOT / "docs/otchety/gl3v/T4/C10/diag"))
import e1_resid as E  # noqa: E402

HG13 = ["r1", "r5", "r22", "rn1", "rn5", "rn22", "vol22", "vol250", "neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew"]


def main(hs=(1, 5, 22)):
    t0 = time.time()
    for h in hs:
        key, s = K.frame(h)
        m, _ = E.build_features(h, key[["date", "ticker", "tp", "y"]])
        if not (m[["date", "ticker"]].values == key[["date", "ticker"]].values).all():
            raise SystemExit("порядок строк признаков ≠ ключу")
        y = key["y"].to_numpy(float)
        oos = key["date"].dt.year.isin(E.YEARS).to_numpy()
        opor = {1: ("HH½",), 5: ("F5c", "P5½"), 22: ("HS22", "M22")}[h]
        opor = {nm: s["F" if nm in ("F5c", "HS22") else nm] for nm in opor}
        g13 = {}
        if h == 5:
            g13 = {"hz_hh": K.other("T4C8H1.unit_h1_O.pkl", "HH½", key), "hz_hg": K.other("T4C10H1.unit_h1_O.pkl", "HG", key)}
        elif h == 22:
            g13 = {"hz_p5": K.other("T4C8H5.unit_h5_O.pkl", "P5½", key), "hz_f5": K.other("T4C9H5.unit_h5_O.pkl", "F5c", key),
                   "hz_hh": K.other("T4C8H1.unit_h1_O.pkl", "HH½", key)}
        X13 = m[HG13].to_numpy(float)
        X13p = np.column_stack([K.shift_sessions(key, X13[:, j]) for j in range(X13.shape[1])])
        print(f"\n## h = {h}: строк {len(key)}, вне выборки 2018–2021 {oos.sum()}; NaN по признакам "
              + ", ".join(f"{c} {int(m[c].isna().sum())}" for c in HG13))
        print("ряд | опора | М17 | Δ % к опоре | SE % | MDE % | p | лет лучше из 4 | R²_u | точка R по годам")
        for on, off in opor.items():
            variants = [("HG-тип 13", X13), ("HG-тип 13, плацебо 252", X13p)]
            if g13:
                Xh = np.column_stack([X13] + [g13[c] - off for c in g13])
                variants.append(("HG-тип 13 + G13 (справочно)", Xh))
            for nm, X in variants:
                eta, pts = E.walk(key, y, off, X, h, "gbm")
                E.line(f"{nm} над {on}", on, key, y, off, eta, oos, h, pts)
                if h != 1 and on in ("F5c", "HS22") and nm == "HG-тип 13":
                    kk = key[oos].reset_index(drop=True)
                    print(f"   весь dev (2017 = опора): М17 {K.m17(key, K.qlike(y, eta)):.5f} против {K.m17(key, K.qlike(y, off)):.5f}")
                    print("   " + K.fmt(K.row(key, y, off, eta, h, f"{nm} над {on}", on)))
                    _ = kk
                if h == 1 and nm == "HG-тип 13":
                    print(f"   сверка: HG C10 весь dev {K.m17(key, K.qlike(y, s['F'])):.5f}; HG-тип весь dev {K.m17(key, K.qlike(y, eta)):.5f}; "
                          f"max |Δ ln F| {float(np.abs(eta - s['F']).max()):.4f}")
        print(f"[{time.time() - t0:.0f} с]")
    print("OK a2")


if __name__ == "__main__":
    sys.exit(main(tuple(int(a) for a in sys.argv[1:]) or (1, 5, 22)))
