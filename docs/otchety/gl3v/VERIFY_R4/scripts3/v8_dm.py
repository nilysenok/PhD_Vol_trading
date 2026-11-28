"""Р4-V3: таблица 3.7 — DM (Ньюи–Уэст, Бартлетт, HLN) на D_t по (45) и стационарный блочный бутстрап; свой код.
Гибрид: h1 — T4C4K f_F (D1 над B0 = L); h5 — HAR-C (резерв); h22 — LightGBM T3c3.F3 (резерв, (67)).
База по умолчанию — версия, которую назвал STAT (FINAL_ZH1/2: 'exact'); флаг us_raw воспроизводит строку, где US.L4 взят БЕЗ КЛ1."""
import math
import sys

import numpy as np
import pandas as pd
from scipy import stats

import v3_core as C

B = 9999
SEED = 20261128   # свой seed, не 2811 автора


def hybrid(h):
    if h == 1:
        d = C.rd(C.SNAP["hyb_h1"]["files"][0])
        return d[["date", "ticker", "rv"]].reset_index(drop=True), [d["f_F"].to_numpy()]
    if h == 5:
        return C.load_ver(C.ver(5, "T1-C3B-HARC-F"))
    return C.load_ver(C.ver(22, "T3c3.F3"))


EXACT = {(1, "HAR-J"): ("T1-FULL-FINAL", "KL1"), (1, "XGBoost"): ("T2-FULL", None), (1, "LightGBM"): ("T3c5.F2f", None),
         (5, "HAR-J"): ("T1-FULL-FINAL", "KL1"), (5, "XGBoost"): ("T2U.Kv.r2", None), (5, "LightGBM"): ("US.L4", None),
         (22, "HAR-J"): ("T1-FULL-FINAL", None), (22, "XGBoost"): ("T2U.Kv", None), (22, "LightGBM"): ("T3c3.F3", None)}


def base_series(model, h, us_raw=False):
    if model in ("GJR-GARCH", "LSTM", "GRU"):
        return C.load_m7(model, h)
    sid, kl = EXACT[(h, model)]
    v = C.ver(h, sid, kl)
    if us_raw and sid == "US.L4":
        d = C.rd(v["files"][0]) if False else None
        fl = [C.rd(p) for p in v["files"]]
        return fl[0][["date", "ticker", "rv"]].reset_index(drop=True), [x.f.to_numpy() for x in fl]
    return C.load_ver(v)


def dt_series(fa, fb):
    """D_t = sum_i (q_b - q_a)_{i,t} / (17 n_i) на общих ключах пары; > 0 — a (гибрид) лучше."""
    k = C.common_keys([fa, fb])
    a = C.restrict(fa, k).sort_values(["date", "ticker"]).reset_index(drop=True)
    b = C.restrict(fb, k).sort_values(["date", "ticker"]).reset_index(drop=True)
    assert (a.date.to_numpy() == b.date.to_numpy()).all() and (a.ticker.to_numpy() == b.ticker.to_numpy()).all()
    d = pd.DataFrame({"date": a.date, "ticker": a.ticker, "d": b.q.to_numpy() - a.q.to_numpy()})
    ni = d.groupby("ticker").size()
    nt = len(ni)
    d["w"] = d.d / (nt * d.ticker.map(ni))
    D = d.groupby("date").w.sum().sort_index()
    return D, len(a), nt, float(d.groupby("ticker").d.mean().mean())


def dm_hln(D, h):
    x = D.to_numpy()
    T = len(x)
    L = h - 1 + math.ceil(4 * (T / 100) ** (2 / 9))
    xm = x.mean()
    e = x - xm
    g0 = (e @ e) / T
    v = g0
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / T
    dm = xm / math.sqrt(v / T)
    hln = dm * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return hln, 1 - stats.t.cdf(hln, T - 1), T, L, xm


def boot_p(D, h, rng):
    x = D.to_numpy()
    T = len(x)
    bl = max(22, 2 * h)
    pnew = 1.0 / bl
    idx = np.empty((B, T), dtype=np.int32)
    idx[:, 0] = rng.integers(0, T, B)
    new = rng.random((B, T)) < pnew
    starts = rng.integers(0, T, (B, T))
    for t in range(1, T):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)
    mb = x[idx].mean(axis=1)
    xm = x.mean()
    return (1 + int(np.sum(mb - xm >= xm))) / (B + 1)


def holm(p, m=9):
    o = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, p[i] * (m - r)))
        adj[i] = run
    return adj


if __name__ == "__main__":
    us_raw = len(sys.argv) > 1 and sys.argv[1] == "raw"
    rng = np.random.default_rng(SEED)
    rows = []
    for fam, models in (("main", ["HAR-J", "XGBoost", "LightGBM"]), ("ext", ["GJR-GARCH", "LSTM", "GRU"])):
        for h in (1, 5, 22):
            hb, hf = hybrid(h)
            fh = C.loss_frame(hb, hf)
            for m in models:
                bb, bf = base_series(m, h, us_raw)
                fb = C.loss_frame(bb, bf)
                D, n, nt, dm17 = dt_series(fh, fb)
                if np.allclose(D.to_numpy(), 0):
                    rows.append((fam, h, m, n, np.nan, 1.0, 1.0, 1.0, dm17)); continue
                hln, p1, T, L, xm = dm_hln(D, h)
                pb = boot_p(D, h, rng)
                rows.append((fam, h, m, n, hln, p1, pb, T, dm17))
    t = pd.DataFrame(rows, columns=["fam", "h", "base", "n", "dm_hln", "p1", "p_boot", "T", "dM17"])
    for fam in ("main", "ext"):
        i = t.fam == fam
        t.loc[i, "p_holm"] = holm(t.loc[i, "p1"].to_numpy())
    pd.set_option("display.width", 200)
    print(t.to_string())
    t.to_csv(C.Path(__file__).parent / f"v8_dm_{'raw' if us_raw else 'cal'}.csv", index=False)
