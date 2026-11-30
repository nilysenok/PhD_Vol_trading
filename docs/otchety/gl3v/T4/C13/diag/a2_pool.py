"""C13 a2: (1) простое включение HAR-C h5 / GRU h22 в пул гибрида — потолок (оракул dev, (б-П) половины дат dev,
PIT-вес по закрытым парам t⁺ < D помесячно) и описание на W22; (2) выход за диапазон обучения и шок 2022 (описание). Только stdout."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

import c13_common as K

S = K.states(K.panel())


def pit_weight(k, y, la, lb, grid=np.linspace(0, 1, 21), min_pairs=5000):
    """w(D) = argmin М17 на закрытых парах t⁺ < D (помесячно, расширяющееся окно); до min_pairs пар — 0."""
    w = np.zeros(len(y))
    dates = pd.to_datetime(k["date"]).dt.to_period("M")
    tp = k["tp"].to_numpy()
    for per in sorted(dates.unique()):
        D = per.to_timestamp()
        cl = tp < np.datetime64(D)
        rows = (dates == per).to_numpy()
        if cl.sum() < min_pairs:
            continue
        best = min(grid, key=lambda g: K.m17(k, K.qlike(y, (1 - g) * lb + g * la), cl))
        w[rows] = best
    return w


def show(k, y, W, nm, lnF, lb):
    out = []
    for w in ("dev", "W22"):
        a, b = K.m17(k, K.qlike(y, lnF), W[w]), K.m17(k, K.qlike(y, lb), W[w])
        r = K.dm(k[W[w]].reset_index(drop=True), K.qlike(y, lnF)[W[w]], K.qlike(y, lb)[W[w]], k.attrs["h"])
        out.append(f"{w} {a:.5f} Δ {K.pct(a, b):+.2f} % p {r['p']}")
    print(f"   {nm:44s} " + " | ".join(out))


for h, base, cand, comps in ((5, "F5c", "HARC", ("F0", "L", "HHd")), (22, "HS22", "GRU", ("M22", "P5d", "GRU"))):
    k = K.attach(K.frame(h), S)
    k.attrs["h"] = h
    W = K.windows(k)
    y = k["y"].to_numpy(float)
    lb, lc = k[base].to_numpy(), k[cand].to_numpy()
    print(f"\n===== h{h}: {base} + w·{cand} =====")
    for w in ("dev", "W22"):
        ws, mv, m0 = K.oracle_w(k, y, lc, lb, W[w])
        print(f"[{w}] оракул w* = {ws:.2f}: М17 {mv:.5f} против {m0:.5f}, Δ {K.pct(mv, m0):+.2f} %")
    # (б-П): веса половин dev (чётные/нечётные месяцы) крест-накрест
    mon = pd.to_datetime(k["date"]).dt.month.to_numpy() % 2
    lnF = lb.copy()
    for half in (0, 1):
        ws, _, _ = K.oracle_w(k, y, lc, lb, W["dev"] & (mon == half))
        r = W["dev"] & (mon == 1 - half)
        lnF[r] = (1 - ws) * lb[r] + ws * lc[r]
        print(f"   вес на половине {half}: {ws:.2f}")
    show(k, y, W, "(б-П) dev крест-накрест", lnF, lb)
    wp = pit_weight(k, y, lc, lb)
    print(f"   PIT-вес: dev среднее {wp[W['dev']].mean():.3f}, W22 среднее {wp[W['W22']].mean():.3f}, max {wp.max():.2f}")
    show(k, y, W, "PIT-вес помесячно", (1 - wp) * lb + wp * lc, lb)
    for wf in (0.1, 0.2, 1 / 3):
        show(k, y, W, f"фиксированный w = {wf:.2f}", (1 - wf) * lb + wf * lc, lb)
    # симплекс весов компонент канала (оракул на dev, применён к W22)
    X = {c: k[c].to_numpy() for c in comps}
    best = None
    for a in itertools.product(np.linspace(0, 1, 21), repeat=len(comps) - 1):
        if sum(a) > 1 + 1e-9:
            continue
        wv = list(a) + [1 - sum(a)]
        lf = sum(wi * X[c] for wi, c in zip(wv, comps))
        v = K.m17(k, K.qlike(y, lf), W["dev"])
        if best is None or v < best[0]:
            best = (v, wv, lf)
    print(f"   симплекс {comps} оракул dev: веса {np.round(best[1], 2).tolist()}")
    show(k, y, W, "симплекс (веса оракула dev)", best[2], lb)
    if h == 22:
        show(k, y, W, "½ M22 + ½ P5d", 0.5 * k["M22"].to_numpy() + 0.5 * k["P5d"].to_numpy(), lb)
        show(k, y, W, "только P5d (h5 гибрид дня d)", k["P5d"].to_numpy(), lb)
        show(k, y, W, "⅓ M22 + ⅓ P5d + ⅓ GRU", (k["M22"] + k["P5d"] + k["GRU"]).to_numpy() / 3, lb)

    print(f"\n-- выход за диапазон: ln RV22 дня d выше максимума прошлых ln RV22 бумаги (строго прошлые строки)")
    lr = k["lR22"].to_numpy()
    tk = k["ticker"].to_numpy()
    ext = np.zeros(len(k), bool)
    for t in np.unique(tk):
        i = np.where(tk == t)[0]
        i = i[np.argsort(k["date"].to_numpy()[i])]
        v = lr[i]
        # максимум с 2015 (панель с начала): по кадру — с 2017; дополняем панелью
        pm = S[S["ticker"] == t].sort_values("date")
        mx = pm["lR22"].cummax().shift(1)
        mxd = dict(zip(pm["date"], mx))
        ext[i] = v > np.array([mxd.get(d, np.inf) for d in k["date"].to_numpy()[i]]) - 0.0
    for w in ("dev", "W22"):
        r = W[w] & ext
        cols = [base, cand] + list(comps)
        if r.sum() == 0:
            print(f"[{w}] строк вне диапазона 0")
            continue
        print(f"[{w}] строк вне диапазона {r.sum()} ({100 * r.mean():.2f} % окна): " + "; ".join(
            f"{c} QLIKE {K.qlike(y, k[c].to_numpy())[r].mean():.3f} bias {np.mean(np.log(y[r]) - k[c].to_numpy()[r]):+.2f}" for c in dict.fromkeys(cols)))
    print("\n-- эпизод шока: даты 2022-01-10…2022-02-25, средние по строкам")
    r = (k["date"] >= "2022-01-10") & (k["date"] <= "2022-02-25")
    for c in dict.fromkeys([base, cand] + list(comps) + (["GRUraw", "X", "L", "HARC22"] if h == 22 else ["HARCraw", "GRU"])):
        print(f"   {c:7s} ln F {k.loc[r, c].mean():+.3f}  bias {np.mean(np.log(y[r]) - k.loc[r, c].to_numpy()):+.3f}  QLIKE {K.qlike(y[r], k.loc[r, c].to_numpy()).mean():.3f}")
    print(f"   ln y {np.log(y[r]).mean():+.3f}; lC22 {k.loc[r, 'lC22'].mean():+.3f}; RVI {k.loc[r, 'lRVI'].mean():+.3f} (2021 среднее {k.loc[k['date'].dt.year == 2021, 'lRVI'].mean():+.3f})")
