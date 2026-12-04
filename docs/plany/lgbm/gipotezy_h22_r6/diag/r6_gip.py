"""Гипотезы H22-32…H22-37 над ENS.K (план — `PLAN_R6.md`, записан до счёта). Слои множителей ячеек, PIT по закрытым парам; контроли; оракулы.

Множитель ячейки j на строке с датой d: c_j = (S_j + n0 · m) / (n_j + n0) [/ m — относительный], где S_j, n_j — сумма RV/F и число закрытых пар (t⁺ ≤ d) ячейки,
m — среднее RV/F закрытых пар пула. F' = F · c^γ, γ ∈ (0; 0,5; 1) — PIT по QLIKE закрытых пар; меньше 60 пар пула — F без изменения (побитно).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from r6_lib import K, Ly, SEEDS, TICKERS
from r6_feat import feats

N0 = 60.0
GG = (0.0, 0.5, 1.0)
LN2 = float(np.log(2.0))


# ---------- метки ячеек (−1 — строка вне ячеек, без изменения)
def lab_32(k: K) -> np.ndarray:
    jn = k.jn
    return np.where(jn == 1, 0, np.where((jn >= 2) & (jn <= 5), 1, np.where(jn >= 6, 2, -1)))


def lab_33(k: K) -> np.ndarray:
    gb, ga = k.gap_b, k.gap_a
    lab = np.full(len(gb), -1)
    known = k.t_known & (k.jn == 0)
    lab = np.where(known & ((gb >= 3) & (ga >= 3)), 3, lab)
    lab = np.where(known & (ga >= 4) & (lab < 0), 2, lab)
    lab = np.where(known & (gb >= 4) & (lab < 0), 1, lab)
    lab = np.where(known & k.t_sat, 0, lab)
    return lab


def reg_bins(k: K) -> np.ndarray:
    r = feats(k)["reg"]
    b = np.digitize(r, [-0.3, 0.0, 0.3, LN2])
    return np.where(np.isfinite(r), b, -1)


def lab_35(k: K) -> np.ndarray:
    q = feats(k)["quiet"]
    return np.where(q, 0, -1)


def lab_36(k: K) -> np.ndarray:
    F = feats(k)
    a = np.digitize(F["mx22F"], [1, 2, 4, 8])
    b = (F["jsh22"] >= 0.2).astype(int)
    ok = np.isfinite(F["mx22F"]) & np.isfinite(F["jsh22"])
    return np.where(ok, a * 2 + b, -1)


# ---------- слой
def mult(k: K, f: np.ndarray, lab: np.ndarray, relative: bool = True, per_ticker: np.ndarray | None = None) -> np.ndarray:
    """Множитель строки по закрытым парам ряда f. per_ticker — метки режима для ячейки «бумага × режим» (усадка: бумага×режим → режим пула → пул)."""
    r = k.rv / f
    Np = k.n_p.astype(float)
    m = k.psum(r) / np.maximum(Np, 1)
    c = np.ones(len(f))
    cells = sorted(set(lab[lab >= 0].tolist()))
    for j in cells:
        I = (lab == j).astype(float)
        S, n = k.psum(r * I), k.psum(I)
        cj = (S + N0 * m) / (n + N0)
        if per_ticker is None:
            c = np.where(lab == j, cj, c)
        else:
            St, nt = k.gsum(r * I), k.gsum(I)
            ctj = (St + N0 * cj) / (nt + N0)
            c = np.where(lab == j, ctj, c)
    if relative:
        c = np.where(lab >= 0, c / m, 1.0)
    else:
        c = np.where(lab >= 0, c, 1.0)
    return np.where((Np >= Ly.MINP) & np.isfinite(c) & (c > 0), c, 1.0)


def apply(k: K, f: np.ndarray, c: np.ndarray) -> np.ndarray:
    def make(g):
        g = np.asarray(g, float)
        return np.where((g == 0) | (c == 1.0), f, f * np.power(c, g))
    gam = Ly.pit(k.pr, make, GG, default=0.0)
    return make(gam)


def layer(k: K, f: np.ndarray, lab: np.ndarray, relative: bool = True, per_ticker: bool = False) -> np.ndarray:
    return apply(k, f, mult(k, f, lab, relative, lab if per_ticker else None))


def roll_lab(k: K, lab: np.ndarray, sh: int = 252) -> np.ndarray:
    out = np.array(lab)
    for sel, _, _ in k.g:
        out[sel] = np.roll(lab[sel], sh)
    return out


def oracle(k: K, lab: np.ndarray) -> np.ndarray:
    r = k.rv / k.ens
    c = np.ones(len(r))
    for j in sorted(set(lab[lab >= 0].tolist())):
        m = lab == j
        c[m] = r[m].mean()
    return k.ens * c


# ---------- гипотезы
def hyp_defs(k: K) -> dict:
    """{id: (метки, относительный, по бумаге)}; для H22-34 метка = номер бумаги × 5 + режим (бумага берётся из gsum, ячейка — режим)."""
    reg = reg_bins(k)
    return {
        "H22-32": (lab_32(k), True, False),
        "H22-33": (lab_33(k), True, False),
        "H22-34а": (reg, False, True),
        "H22-34б": (reg, True, True),
        "H22-35": (lab_35(k), True, False),
        "H22-36": (lab_36(k), True, False),
    }


def seq37(k: K, f: np.ndarray, labs: list) -> np.ndarray:
    x = f
    for lab in labs:
        x = layer(k, x, lab, True, False)
    return x


def tables(k: K) -> dict:
    H = hyp_defs(k)
    rows, ser = [], {}
    for hid, (lab, rel, pt) in H.items():
        f = layer(k, k.ens, lab, rel, pt)
        seeds = {s: layer(k, k.ens_s[s], lab, rel, pt) for s in SEEDS}
        ctrl = layer(k, k.ens, roll_lab(k, lab), rel, pt)
        cells = int((lab >= 0).sum())
        rows.append(k.row("G1", hid, f, "кандидат", seeds, ctrl, note=f"строк в ячейках {cells}"))
        ser[hid] = f
    labs = [H["H22-32"][0], H["H22-33"][0], H["H22-35"][0], H["H22-36"][0]]
    f = seq37(k, k.ens, labs)
    seeds = {s: seq37(k, k.ens_s[s], labs) for s in SEEDS}
    ctrl = seq37(k, k.ens, [roll_lab(k, x) for x in labs])
    rows.append(k.row("G1", "H22-37", f, "кандидат (сочетание до счёта)", seeds, ctrl))
    ser["H22-37"] = f
    G1 = pd.DataFrame(rows)

    # оракулы
    orow = []
    for hid in ("H22-32", "H22-33", "H22-34а", "H22-35", "H22-36"):
        lab = H[hid][0]
        if hid == "H22-34а":
            lab = np.where(lab >= 0, np.array([TICKERS.index(t) for t in k.tk]) * 5 + lab, -1)
        orow.append(k.row("G2", f"оракул ячеек {hid[:6]}", oracle(k, lab), "оракул, не ожидание"))
    orow.append(k.row("G2", "оракул общий множитель", oracle(k, np.zeros(len(k.rv), int)), "оракул, не ожидание"))
    orow.append(k.row("G2", "оракул множитель года", oracle(k, k.yr - 2017), "оракул, не ожидание"))
    tki = np.array([TICKERS.index(t) for t in k.tk])
    orow.append(k.row("G2", "оракул бумага × год", oracle(k, tki * 5 + (k.yr - 2017)), "оракул, не ожидание"))
    G2 = pd.DataFrame(orow)

    # где работает: доля эффекта кандидатов вне 2020 года и γ / средний множитель по годам
    det = []
    for hid, f in ser.items():
        lr = np.log(f / k.ens)
        d = pd.DataFrame({"y": k.yr, "lr": lr, "ch": lr != 0})
        g = d.groupby("y").agg(строк_изменено=("ch", "sum"), ср_ln_множителя=("lr", "mean"), max_abs_ln=("lr", lambda s: float(np.abs(s).max())))
        for y, r in g.iterrows():
            det.append({"гипотеза": hid, "год": int(y)} | r.to_dict())
    G3 = pd.DataFrame(det)
    return {"G1_gipotezy.csv": G1, "G2_orakuly.csv": G2, "G3_po_godam.csv": G3}
