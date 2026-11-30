"""C12, А4 (dev, потолок): кандидаты упрощения по (42) против действующих F — потеря М17 dev точечно, верхняя граница
одностороннего 90 % интервала (блочный бутстрап по датам, B = 2000, `a3_hyp.boot_upper`), годы, бумаги.

h1: HGMa (13 признаков, 6 монотонны), HGMb (6 признаков, все монотонны) против HG (весь dev, 2017 — опора HH½, как у HG).
h5: F5s = ⅔(½F⁰ + ½L[S4.S1]) + ⅓HH½(d) против F5c.
h22: HS22s = ⅔(½X[Kc] + ½L) + ⅓P5½(d) против HS22; HS22ss — то же, но P5½(d) с L[S4.S1] (вход h5 того же выпуска, если F5s принят).
Мощность (42): P(точечная потеря + 1,2816·SE ≤ 1,0 %) ≈ Φ((1,0 − ℓ − 1,2816·SE)/SE), SE — DM (STAT_CARD).
"""
import sys

import numpy as np
from scipy.stats import norm

import a3_hyp as A
import c12_common as K

E = A.E


def simp(key, y, base, alt, h, nm, bn):
    la, lb = K.qlike(y, alt), K.qlike(y, base)
    loss = 100 * (K.m17(key, la) / K.m17(key, lb) - 1)
    up = A.boot_upper(key, la, lb, h)
    r = K.row(key, y, base, alt, h, nm, bn)
    pw = norm.cdf((1.0 - loss - 1.2816 * r["se_pct"]) / r["se_pct"])
    print(f"{nm} к {bn}: потеря {loss:+.3f} % (≤ 0,5 %: {'да' if loss <= 0.5 else 'нет'}); верхняя граница 90 % {up:+.3f} % "
          f"(≤ 1,0 %: {'да' if up <= 1.0 else 'нет'}); мощность (42) ≈ {pw:.2f}")
    print("   " + K.fmt(r))


def main(hs=(1, 5, 22)):
    for h in hs:
        key, s = K.frame(h)
        y = key["y"].to_numpy(float)
        print(f"\n## h = {h}")
        if h == 1:
            m, _ = E.build_features(h, key[["date", "ticker", "tp", "y"]])
            pa = E.GBM_P | {"monotone_constraints": [A.MONO.get(c, 0) for c in A.HG13]}
            pb = E.GBM_P | {"monotone_constraints": [A.MONO[c] for c in A.HGMB]}
            ea, _ = A.walk_p(key, y, s["HH½"], m[A.HG13].to_numpy(float), h, pa)
            eb, _ = A.walk_p(key, y, s["HH½"], m[A.HGMB].to_numpy(float), h, pb)
            simp(key, y, s["F"], ea, h, "HGMa", "HG")
            simp(key, y, s["F"], eb, h, "HGMb", "HG")
        elif h == 5:
            hh = K.other("T4C8H1.unit_h1_O.pkl", "HH½", key)
            l4 = K.r9("L5.S4S1", key)["lf"]
            simp(key, y, s["F"], 2 / 3 * (0.5 * s["F0"] + 0.5 * l4) + hh / 3, h, "F5s", "F5c")
        else:
            p5 = K.other("T4C8H5.unit_h5_O.pkl", "P5½", key)
            kc = K.r9("X22.Kc", key)["lf"]
            fr5 = K.c7in.frame(5, "dev")
            fr5["date"] = K.pd.to_datetime(fr5["date"])
            k5 = fr5[["date", "ticker", "tp", "y"]].reset_index(drop=True)
            l4_5 = K.r9("L5.S4S1", k5)["lf"]
            p5s_tab = k5[["date", "ticker"]].assign(v=0.5 * fr5["lk"].to_numpy() + 0.5 * l4_5)
            p5s = K._align(key, p5s_tab, "v", "P5½s(d)")
            if np.abs(K._align(key, k5[["date", "ticker"]].assign(v=0.5 * fr5["lk"].to_numpy() + 0.5 * fr5["ll"].to_numpy()), "v", "P5½(d)") - p5).max() > 1e-12:
                raise SystemExit("P5½(d) из кадра C7 ≠ P5½ единицы C8")
            simp(key, y, s["F"], 2 / 3 * (0.5 * kc + 0.5 * s["L"]) + p5 / 3, h, "HS22s", "HS22")
            simp(key, y, s["F"], 2 / 3 * (0.5 * kc + 0.5 * s["L"]) + p5s / 3, h, "HS22ss", "HS22")
    print("OK a4")


if __name__ == "__main__":
    sys.exit(main(tuple(int(a) for a in sys.argv[1:]) or (1, 5, 22)))
