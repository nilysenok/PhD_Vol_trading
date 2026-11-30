"""C12, А1 (dev, потолок): замена компонент каналов на версии R9; корреляции ошибок; оракул и (б-П) геометрических пулов.

Для каждого h:
- канал действующего F пересобирается с заменой одной компоненты (или добавлением третьей) — пул без параметров;
- новый F получается той же формулой, что действующий (h5: ⅔ канал + ⅓ гибрид h1 дня d; h22: ⅔ канал + ⅓ гибрид h5 дня d);
  на h1 канал HH½ под HG не пересобирается здесь (деревья HG над новым пулом — А2);
- строки: М17, Δ % к действующему каналу и к действующему F, годы, бумаги, DM (STAT_CARD, одностор.), MDE;
- оракул весов на симплексе (весь dev, потолок) и (б-П): веса подобраны на половине дат, применены к другой.
"""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import c12_common as K


def simplex_w(key, y, L, mask=None):
    """Веса геометрического пула на симплексе по минимуму М17 (softmax-параметризация, старт — равные)."""
    tk = key["ticker"].to_numpy()
    m = np.ones(len(y), bool) if mask is None else mask
    n = len(L)
    cnt = pd.Series(tk[m]).map(pd.Series(tk[m]).value_counts()).to_numpy()
    w_row = 1.0 / cnt / len(np.unique(tk[m]))
    A = np.vstack([l[m] for l in L])

    def f(z):
        w = np.exp(z - z.max())
        w /= w.sum()
        e = A.T @ w
        r = y[m] * np.exp(-e)
        val = float(np.sum(w_row * (r - np.log(r) - 1)))
        gr_e = w_row * (1 - r)
        g_w = A @ gr_e
        return val, w * (g_w - w @ g_w)

    z = minimize(f, np.zeros(n), jac=True, method="L-BFGS-B").x
    w = np.exp(z - z.max())
    return w / w.sum()


def oracle_and_half(key, y, L):
    d = key["date"]
    cut = np.sort(d.unique())[d.nunique() // 2]
    half = (d <= cut).to_numpy()
    wa = simplex_w(key, y, L)
    w1, w2 = simplex_w(key, y, L, half), simplex_w(key, y, L, ~half)
    A = np.vstack(L)
    lf = np.where(half, A.T @ w2, A.T @ w1)
    return wa, w1, w2, A.T @ wa, lf


def pr(key, y, base, alt, h, nm, bn):
    print(K.fmt(K.row(key, y, base, alt, h, nm, bn)))


def main(hs=(1, 5, 22)):
    for h in hs:
        key, s = K.frame(h)
        y = key["y"].to_numpy(float)
        print(f"\n## h = {h}: строк {len(key)}\n{K.HEAD}")
        if h == 1:
            xs = K.r9("X1.S5S1", key)["lf"]
            j = K.r9("J1.K1E1", key)["lf"]
            H = s["HH½"]
            cands = {"HH⅓X = ⅓B0c8+⅓LIN+⅓X(S5.S1)": (s["B0c8"] + s["LIN"] + xs) / 3,
                     "HHX½ = ½HH½+½X(S5.S1)": 0.5 * H + 0.5 * xs,
                     "HH⅓L = ⅓B0c8+⅓LIN+⅓L(F2f)": (s["B0c8"] + s["LIN"] + s["L"]) / 3,
                     "HH¼XL = ¼(B0c8+LIN+X+L)": (s["B0c8"] + s["LIN"] + xs + s["L"]) / 4,
                     "B0X½ = ½B0c8+½X(S5.S1)": 0.5 * s["B0c8"] + 0.5 * xs,
                     "LINX½ = ½LIN+½X(S5.S1)": 0.5 * s["LIN"] + 0.5 * xs}
            for nm, v in cands.items():
                pr(key, y, H, v, h, nm, "HH½")
            for nm in ("HH⅓X = ⅓B0c8+⅓LIN+⅓X(S5.S1)", "HHX½ = ½HH½+½X(S5.S1)"):
                pr(key, y, s["F"], cands[nm], h, nm, "F=HG")
            comp = {"B0c8": s["B0c8"], "LIN": s["LIN"], "K": s["K"], "X_old(T2-FULL)": s["X"], "X(S5.S1)": xs, "L(F2f)": s["L"], "J(K1E1)": j,
                    "HH½": H, "HG": s["F"]}
            sets = {"{B0c8, LIN, X(S5.S1)}": ["B0c8", "LIN", "X(S5.S1)"], "{B0c8, LIN, X, L, K}": ["B0c8", "LIN", "X(S5.S1)", "L(F2f)", "K"],
                    "{HG, X(S5.S1)}": ["HG", "X(S5.S1)"]}
            ref = {"{B0c8, LIN, X(S5.S1)}": ("HH½", H), "{B0c8, LIN, X, L, K}": ("HH½", H), "{HG, X(S5.S1)}": ("F=HG", s["F"])}
        elif h == 5:
            k2, d1 = K.r9("X5.K2", key)["lf"], K.r9("X5.D1", key)["lf"]
            l4, jf, je = K.r9("L5.S4S1", key)["lf"], K.r9("J5.FINAL", key)["lf"], K.r9("J5.E2P6", key)["lf"]
            hh = K.other("T4C8H1.unit_h1_O.pkl", "HH½", key)
            hg = K.other("T4C10H1.unit_h1_O.pkl", "HG", key)
            P = s["P5½"]
            chans = {"P5½(L=S4.S1)": 0.5 * s["F0"] + 0.5 * l4,
                     "P5½(F0=HAR-J FINAL)": 0.5 * jf + 0.5 * s["L"],
                     "P5⅓X(K2) = ⅓F0+⅓L+⅓K2": (s["F0"] + s["L"] + k2) / 3,
                     "P5⅓X(D1) = ⅓F0+⅓L+⅓D1": (s["F0"] + s["L"] + d1) / 3,
                     "P5⅓J = ⅓F0+⅓L+⅓HAR-J": (s["F0"] + s["L"] + jf) / 3}
            for nm, v in chans.items():
                pr(key, y, P, v, h, nm, "P5½")
            for nm, v in chans.items():
                pr(key, y, s["F"], 2 / 3 * v + hh / 3, h, f"F5c[{nm}] = ⅔·канал+⅓HH½", "F=F5c")
            pr(key, y, s["F"], 2 / 3 * P + hg / 3, h, "F5g = ⅔P5½+⅓HG(d)", "F=F5c")
            pr(key, y, P, 2 / 3 * P + hg / 3, h, "F5g = ⅔P5½+⅓HG(d)", "P5½")
            pr(key, y, s["F"], 0.5 * P + 0.5 * hg, h, "F5g½ = ½P5½+½HG(d)", "F=F5c")
            comp = {"F0(HAR-C)": s["F0"], "L(R2)": s["L"], "L(S4.S1)": l4, "X_old(Kv.r2)": s["X"], "X(K2)": k2, "X(D1)": d1,
                    "J(FINAL)": jf, "J(E2P6)": je, "HH½(d)": hh, "HG(d)": hg, "P5½": P, "F5c": s["F"]}
            sets = {"{F0, L, X(D1)}": ["F0(HAR-C)", "L(R2)", "X(D1)"], "{P5½, HH½(d)}": ["P5½", "HH½(d)"], "{P5½, HG(d)}": ["P5½", "HG(d)"],
                    "{F0, L, HG(d)}": ["F0(HAR-C)", "L(R2)", "HG(d)"]}
            ref = {"{F0, L, X(D1)}": ("P5½", P), "{P5½, HH½(d)}": ("F=F5c", s["F"]), "{P5½, HG(d)}": ("F=F5c", s["F"]),
                   "{F0, L, HG(d)}": ("F=F5c", s["F"])}
        else:
            kc, jb, jf = K.r9("X22.Kc", key)["lf"], K.r9("J22.J1b", key)["lf"], K.r9("J22.FINAL", key)["lf"]
            p5 = K.other("T4C8H5.unit_h5_O.pkl", "P5½", key)
            f5 = K.other("T4C9H5.unit_h5_O.pkl", "F5c", key)
            hg = K.other("T4C10H1.unit_h1_O.pkl", "HG", key)
            hh = K.other("T4C8H1.unit_h1_O.pkl", "HH½", key)
            M = s["M22"]
            chans = {"M22(X=Kc)": 0.5 * kc + 0.5 * s["L"],
                     "M⅓J = ⅓X+⅓L+⅓J1b": (s["X"] + s["L"] + jb) / 3,
                     "M⅓C = ⅓X+⅓L+⅓HAR-C22": (s["X"] + s["L"] + s["F0"]) / 3,
                     "M⅓Jc = ⅓Kc+⅓L+⅓J1b": (kc + s["L"] + jb) / 3,
                     "M¼JC = ¼(X+L+J1b+HAR-C22)": (s["X"] + s["L"] + jb + s["F0"]) / 4,
                     "MJ½ = ½M22+½J1b": 0.5 * M + 0.5 * jb}
            for nm, v in chans.items():
                pr(key, y, M, v, h, nm, "M22")
            for nm, v in chans.items():
                pr(key, y, s["F"], 2 / 3 * v + p5 / 3, h, f"HS22[{nm}] = ⅔·канал+⅓P5½(d)", "F=HS22")
            pr(key, y, s["F"], 2 / 3 * M + f5 / 3, h, "HS22f = ⅔M22+⅓F5c(d)", "F=HS22")
            pr(key, y, s["F"], 2 / 3 * M + hg / 3, h, "HS22g = ⅔M22+⅓HG(d)", "F=HS22")
            comp = {"X(K3)": s["X"], "X(Kc)": kc, "L(F3)": s["L"], "C22(HAR-C)": s["F0"], "J(J1b)": jb, "J(FINAL)": jf,
                    "P5½(d)": p5, "F5c(d)": f5, "HH½(d)": hh, "HG(d)": hg, "M22": M, "HS22": s["F"]}
            sets = {"{X, L, J1b}": ["X(K3)", "L(F3)", "J(J1b)"], "{X, L, HAR-C22}": ["X(K3)", "L(F3)", "C22(HAR-C)"],
                    "{M22, P5½(d)}": ["M22", "P5½(d)"], "{M22, J1b, P5½(d)}": ["M22", "J(J1b)", "P5½(d)"],
                    "{X, L, J1b, C22, P5½(d)}": ["X(K3)", "L(F3)", "J(J1b)", "C22(HAR-C)", "P5½(d)"]}
            ref = {"{X, L, J1b}": ("M22", M), "{X, L, HAR-C22}": ("M22", M), "{M22, P5½(d)}": ("F=HS22", s["F"]),
                   "{M22, J1b, P5½(d)}": ("F=HS22", s["F"]), "{X, L, J1b, C22, P5½(d)}": ("F=HS22", s["F"])}
        print("\n### Корреляции ошибок u = ln y − ln F (после вычета среднего бумаги); М17 компонент")
        for nm, v in comp.items():
            print(f"  {nm}: М17 {K.m17(key, K.qlike(y, v)):.5f}")
        with np.printoptions(linewidth=250):
            print(K.corr_u(key, y, comp).to_string())
        print("\n### Оракул весов (весь dev) и (б-П) — потолок")
        for nm, cols in sets.items():
            wa, w1, w2, lo, lh = oracle_and_half(key, y, [comp[c] for c in cols])
            bn, bv = ref[nm]
            print(f"  {nm}: w* = {np.round(wa, 3).tolist()}; половины {np.round(w1, 3).tolist()} / {np.round(w2, 3).tolist()}")
            pr(key, y, bv, lo, h, f"оракул {nm}", bn)
            pr(key, y, bv, lh, h, f"(б-П) {nm}", bn)
    print("OK a1")


if __name__ == "__main__":
    sys.exit(main(tuple(int(a) for a in sys.argv[1:]) or (1, 5, 22)))
