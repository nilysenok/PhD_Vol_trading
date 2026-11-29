"""C8 диагностика 1 (arhitektor, Р6-ARH8, толкование (71)): корреляции ошибок и оракулы смесей по сохранённым рядам dev.

Только чтение рядов единиц C7 и C5 (`data/regen/gl3v/T4/T4C7H<h>.unit_h<h>_O.pkl`, `T4C5H<h>.unit_h<h>_O.pkl`), кадр dev (t⁺ ≤ 2021-12-31).
Оракулы подогнаны на тех же строках — потолок, не прогноз и не выбор; в реестр не входят. Честная половина (б-П) — вес с другой половины дат.
Пишет только stdout. Запуск: python3 docs/otchety/gl3v/T4/C8/diag/d1_mix.py > scratchpad/d1_mix.txt
"""
from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, t as tdist

ROOT = Path(__file__).resolve().parents[6]
T4 = ROOT / "data/regen/gl3v/T4"
END = pd.Timestamp("2021-12-31")


def load(h: int):
    u7 = pickle.load(open(T4 / f"T4C7H{h}.unit_h{h}_O.pkl", "rb"))
    u5 = pickle.load(open(T4 / f"T4C5H{h}.unit_h{h}_O.pkl", "rb"))
    k7, k5 = u7["key"].reset_index(drop=True), u5["key"].reset_index(drop=True)
    assert k7[["date", "ticker", "tp"]].equals(k5[["date", "ticker", "tp"]]), "ключи C7 и C5 различаются"
    assert np.array_equal(k7["y"].to_numpy(), k5["y"].to_numpy())
    assert (pd.to_datetime(k7["tp"]) <= END).all()
    s = {}
    for nm in ("H", "X", "L"):
        s[nm] = u5["series"][nm]
    for nm, v in u7["series"].items():
        s[nm] = v
    return k7, s, u7


def as_ln(v: np.ndarray) -> np.ndarray:
    return v if np.nanmedian(v) < 0 else np.log(v)


def qlike(y, lnf):
    r = y / np.exp(lnf)
    return r - np.log(r) - 1.0


def m17(key, loss):
    return pd.Series(loss).groupby(key["ticker"].to_numpy()).mean().mean()


def dm(key, l_alt, l_base, h):
    """Свёртка по датам: d_t = среднее по бумагам (l_alt − l_base); NW Бартлетт, HLN, одностор. H1: alt лучше."""
    d = pd.Series(l_alt - l_base).groupby(key["date"].to_numpy()).mean().to_numpy()
    b = pd.Series(l_base).groupby(key["date"].to_numpy()).mean().to_numpy()
    T = len(d)
    L = h - 1 + math.ceil(4 * (T / 100) ** (2 / 9))
    e = d - d.mean()
    v = float(np.sum(e * e)) / T
    for j in range(1, L + 1):
        v += 2 * (1 - j / (L + 1)) * float(np.sum(e[j:] * e[:-j])) / T
    se = math.sqrt(v / T)
    stat = d.mean() / se
    hln = math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    st = stat * hln
    p = tdist.cdf(st, T - 1)  # H1: mean d < 0
    se_pct = 100 * se / b.mean()
    return dict(T=T, L=L, d_pct=-100 * d.mean() / b.mean(), se_pct=se_pct, mde_pct=2.123 * se_pct, p=p)


def corr_block(key, s, names):
    y = np.log(key["y"].to_numpy())
    U = pd.DataFrame({n: y - s[n] for n in names})
    pooled = U.corr()
    dem = U.groupby(key["ticker"].to_numpy()).transform(lambda c: c - c.mean())
    per = [g.corr() for _, g in U.groupby(key["ticker"].to_numpy())]
    med = pd.concat(per).groupby(level=0).median().loc[names, names]
    return pooled, dem.corr(), med


def oracle_w(key, y, a, b, mask=None):
    ws = np.linspace(0, 1, 101)
    m = np.ones(len(y), bool) if mask is None else mask
    kk = key[m]
    vals = [m17(kk, qlike(y[m], (1 - w) * a[m] + w * b[m])) for w in ws]
    i = int(np.argmin(vals))
    return ws[i], vals[i]


def simplex_oracle(key, y, mats):
    X = np.column_stack(mats)

    def f(z):
        w = np.exp(z - z.max())
        w /= w.sum()
        return m17(key, qlike(y, (X * w).sum(axis=1)))
    z0 = np.zeros(X.shape[1])
    r = minimize(f, z0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-9))
    w = np.exp(r.x - r.x.max())
    return w / w.sum(), r.fun


def report(h: int, pairs, sets, corr_names):
    key, s, u7 = load(h)
    s = {k: as_ln(v) for k, v in s.items()}
    y = key["y"].to_numpy()
    print(f"\n######## h = {h}: строк {len(key)}, дат {key['date'].nunique()}")
    print("М17 dev (сверка с scores единицы):")
    for nm in s:
        mm = m17(key, qlike(y, s[nm]))
        ref = u7["scores"].get(nm, {}).get("m17")
        print(f"  {nm:7s} {mm:.6f}" + (f"  (scores {ref:.6f})" if ref is not None else ""))
    pooled, dem, med = corr_block(key, s, corr_names)
    print("\ncorr ошибок u = ln y − ln F, пул:")
    print(pooled.round(4).to_string())
    print("\ncorr ошибок после вычета среднего бумаги:")
    print(dem.round(4).to_string())
    print("\ncorr ошибок, медиана по 17 бумагам:")
    print(med.round(4).to_string())
    dates = pd.to_datetime(key["date"])
    half = dates <= dates.drop_duplicates().sort_values().iloc[key["date"].nunique() // 2]
    years = dates.dt.year.to_numpy()
    for a, b in pairs:
        la, lb = s[a], s[b]
        base = m17(key, qlike(y, la))
        w, v = oracle_w(key, y, la, lb)
        w1, _ = oracle_w(key, y, la, lb, half.to_numpy())
        w2, _ = oracle_w(key, y, la, lb, ~half.to_numpy())
        hp = np.where(half, (1 - w2) * la + w2 * lb, (1 - w1) * la + w1 * lb)
        vh = m17(key, qlike(y, hp))
        v5 = m17(key, qlike(y, 0.5 * la + 0.5 * lb))
        print(f"\n--- пара {a} → {b}: ln F = (1 − w)·ln {a} + w·ln {b}; база {a} М17 {base:.6f}, {b} {m17(key, qlike(y, lb)):.6f}")
        print(f"  оракул пост. w* = {w:.2f}: М17 {v:.6f}, выигрыш к {a} {100 * (1 - v / base):+.2f} %")
        print(f"  (б-П) честная половина: w1 = {w1:.2f}, w2 = {w2:.2f}: М17 {vh:.6f}, {100 * (1 - vh / base):+.2f} %")
        print(f"  справочно w = 0,50: М17 {v5:.6f}, {100 * (1 - v5 / base):+.2f} %")
        lw = qlike(y, (1 - w) * la + w * lb)
        print("  DM оракула к базе:", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in dm(key, lw, qlike(y, la), h).items()})
        print("  DM (б-П) к базе:", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in dm(key, qlike(y, hp), qlike(y, la), h).items()})
        print("  DM второго ряда к базе:", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in dm(key, qlike(y, lb), qlike(y, la), h).items()})
        wy = {}
        for yr in sorted(set(years)):
            m = years == yr
            wy[int(yr)] = oracle_w(key, y, la, lb, m)[0]
        print("  оракул w по годам даты:", wy)
        wt = {}
        lt = np.empty(len(y))
        for tk in sorted(key["ticker"].unique()):
            m = (key["ticker"] == tk).to_numpy()
            wt[tk] = oracle_w(key, y, la, lb, m)[0]
            lt[m] = (1 - wt[tk]) * la[m] + wt[tk] * lb[m]
        vt = m17(key, qlike(y, lt))
        print(f"  оракул w по бумаге: М17 {vt:.6f}, {100 * (1 - vt / base):+.2f} %; w: {wt}")
        # годы и бумаги, где второй ряд лучше базы
        la_l, lb_l = qlike(y, la), qlike(y, lb)
        yb = {int(yr): round(100 * (1 - m17(key[years == yr], lb_l[years == yr]) / m17(key[years == yr], la_l[years == yr])), 2) for yr in sorted(set(years))}
        print(f"  {b} к {a} по годам, %: {yb}")
    for nm, names in sets:
        w, v = simplex_oracle(key, y, [s[n] for n in names])
        best = min(m17(key, qlike(y, s[n])) for n in names)
        print(f"\n=== оракул пост. выпуклых весов в ln, набор {nm} {names}: М17 {v:.6f}, к лучшему в наборе {100 * (1 - v / best):+.2f} %; w = {np.round(w, 3).tolist()}")
    for run in ("ANC", "LIN"):
        r = u7.get("rfit", {}).get(run)
        if r is not None:
            import json
            ww = [json.loads(p).get("w") if isinstance(p, str) else None for p in r["params"]]
            pt = r["point"].tolist()
            print(f"\nRFit {run}: w по месяцам (активные):", [None if x is None else round(x, 3) for x, a in zip(ww, r["active"]) if a])
            print(f"RFit {run}: точка сетки по месяцам:", [p for p, a in zip(pt, r["active"]) if a])


if __name__ == "__main__":
    report(1, pairs=[("B0", "LIN"), ("B0", "GBM"), ("B0", "ANC"), ("LIN", "L"), ("B0", "F0")],
           sets=[("гибриды", ["B0", "LIN"]), ("компоненты+оба гибрида", ["F0", "X", "L", "B0", "LIN"]), ("компоненты+B0", ["F0", "X", "L", "B0"])],
           corr_names=["F0", "X", "L", "B0", "ANC", "LIN", "GBM"])
    # h5, h22: X, L — ряды единицы C5 (версии каналов C5, не обязательно каналы C7; каналы C7 — d2_chan.py)
    report(5, pairs=[("F0", "ANC"), ("F0", "L"), ("F0", "X"), ("ANC", "L"), ("ANC", "LIN")],
           sets=[("ядро+каналы", ["F0", "X", "L"]), ("ядро+каналы+ANC", ["F0", "X", "L", "ANC"])],
           corr_names=["F0", "X", "L", "ANC", "LIN"])
    report(22, pairs=[("B0", "ANC"), ("B0", "F0"), ("F0", "ANC")],
           sets=[("ядро+каналы", ["F0", "X", "L"]), ("ядро+каналы+ANC", ["F0", "X", "L", "ANC"])],
           corr_names=["F0", "X", "L", "ANC"])
