"""Р4-V п.3: проверка простоты (42) — М17 dev, потеря, верхняя 90 % граница (свой стационарный блочный бутстрап, B=2000, seed 2811).
Ряды берутся из сохранённых файлов (модели не пересчитываются); КЛ1/КЛ4 для US-рядов пересчитаны своим кодом (проверены на KAL-файлах)."""
import sys
import numpy as np, pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/"
DEVEND = pd.Timestamp("2021-12-31")


def rd(p):
    d = pd.read_parquet(R + p)
    d["date"] = pd.to_datetime(d["date"])
    if "tp" in d:
        d["tp"] = pd.to_datetime(d["tp"])
    return d


def tp_panel(h):
    d = rd("T1/T1s.S1.KL0.dev.h%d.parquet" % h)
    return d.set_index(["date", "ticker"])["tp"]


def calibrate(d, kind):
    """d: date,ticker,rv,f,tp (одно зерно). Множитель по закрытым парам t⁺ ≤ d, расширяющееся окно, ≥ 60 пар иначе 1."""
    d = d[(d.tp <= DEVEND) & (d.rv > 0)].copy().reset_index(drop=True)
    e = np.log(d.rv.to_numpy() / d.f.to_numpy())
    r = d.rv.to_numpy() / d.f.to_numpy()
    o = np.argsort(d.tp.to_numpy(), kind="stable")
    tps = d.tp.to_numpy()[o]
    c = np.ones(len(d))
    if kind == "KL1":
        n = np.arange(1, len(o) + 1); s1 = np.cumsum(e[o]); s2 = np.cumsum(e[o] ** 2)
        k = np.searchsorted(tps, d.date.to_numpy(), side="right")  # число пар с tp <= date
        ok = k >= 60
        kk = np.where(ok, k, 1) - 1
        nn, a, b = n[kk], s1[kk], s2[kk]
        var = (b - a * a / nn) / (nn - 1)
        c = np.where(ok, np.exp(var / 2), 1.0)
    elif kind == "KL4":
        for t, g in d.groupby("ticker"):
            ix = g.index.to_numpy()
            oo = ix[np.argsort(d.tp.to_numpy()[ix], kind="stable")]
            tt = d.tp.to_numpy()[oo]; cs = np.cumsum(r[oo])
            k = np.searchsorted(tt, d.date.to_numpy()[ix], side="right")
            ok = k >= 60
            c[ix] = np.where(ok, cs[np.where(ok, k, 1) - 1] / np.where(ok, k, 1), 1.0)
    d["c"] = c; d["fc"] = d.f * c
    return d


SEEDMODE = "geo"  # "geo": среднее ln по зёрнам; "s0": первое зерно (как stat/series.py:27); "lossavg": среднее QLIKE зёрен


def _q(y, f):
    return y / f - np.log(y / f) - 1


def combine(parts):
    """среднее ln по зёрнам -> f (по общим ключам)"""
    base = parts[0][["date", "ticker", "rv", "tp"]].copy()
    if SEEDMODE == "s0":
        parts = parts[:1]
    if SEEDMODE == "lossavg":  # потеря версии = среднее по зёрнам QLIKE каждого зерна
        base["q"] = np.mean([_q(p["rv"].to_numpy(), p["fc"].to_numpy()) for p in parts], axis=0)
    ln = np.mean([np.log(p["fc"].to_numpy()) for p in parts], axis=0)
    base["f"] = np.exp(ln)
    return base


def kal(p):
    d = rd(p)
    sc = sorted(c for c in d.columns if c.startswith("f_s"))
    if SEEDMODE == "s0":
        sc = sc[:1]
    out = d[["date", "ticker", "rv", "tp"]].copy()
    out["f"] = np.exp(np.mean([np.log(d[c]) for c in sc], axis=0))
    if SEEDMODE == "lossavg":
        out["q"] = np.mean([_q(d["rv"].to_numpy(), d[c].to_numpy()) for c in sc], axis=0)
    return out[(out.tp <= DEVEND) & (out.rv > 0)]


def raw_us(prefix, seeds, h, kind):
    tp = tp_panel(h)
    parts = []
    for s in seeds:
        d = rd(prefix % s)
        d = d.merge(tp.rename("tp").reset_index(), on=["date", "ticker"], how="left", validate="1:1")
        parts.append(calibrate(d.dropna(subset=["tp"]), kind))
    return combine(parts)


def qlike(x):
    return x.rv / x.f - np.log(x.rv / x.f) - 1


def stat_idx(T, block, B, rng):
    pos = np.arange(T)
    new = rng.random((B, T)) < 1.0 / block
    new[:, 0] = True
    start = rng.integers(0, T, size=(B, T))
    last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    return (np.take_along_axis(start, last, axis=1) + (pos - last)) % T


def compare(a, b, h, B=2000, seed=2811, variant="same_draws"):
    m = a.merge(b, on=["date", "ticker"], suffixes=("_a", "_b"), validate="1:1")
    m["qa"], m["qb"] = (m.rv_a / m.f_a - np.log(m.rv_a / m.f_a) - 1), (m.rv_b / m.f_b - np.log(m.rv_b / m.f_b) - 1)
    if SEEDMODE == "lossavg":
        m["qa"] = m["q_a"] if "q_a" in m else m["qa"]
        m["qb"] = m["q_b"] if "q_b" in m else m["qb"]
    ta = m.groupby("ticker")[["qa", "qb"]].mean()
    assert len(ta) == 17
    Ma, Mb = ta.qa.mean(), ta.qb.mean()
    loss = 100 * (Ma / Mb - 1)
    dates = np.sort(m.date.unique()); tk = sorted(m.ticker.unique())
    ri = np.searchsorted(dates, m.date.to_numpy()); ci = np.array([tk.index(t) for t in m.ticker])
    A = np.zeros((len(dates), 17)); Bm = np.zeros_like(A); P = np.zeros_like(A)
    A[ri, ci], Bm[ri, ci], P[ri, ci] = m.qa, m.qb, 1.0
    T = len(dates); blk = max(22, 2 * h)
    rng = np.random.default_rng(seed)
    lam = []
    for s in range(0, B, 500):
        c = min(500, B - s)
        if variant == "same_draws":
            idx = stat_idx(T, blk, c, rng)
        else:  # иной порядок розыгрыша: свой цикл по выборкам, длины блоков геометрические
            idx = np.empty((c, T), int)
            for i in range(c):
                p = 0
                while p < T:
                    L = rng.geometric(1.0 / blk); st = int(rng.integers(0, T))
                    L = min(L, T - p)
                    idx[i, p:p + L] = (st + np.arange(L)) % T; p += L
        W = np.stack([np.bincount(r, minlength=T) for r in idx]).astype(float)
        cnt = W @ P
        with np.errstate(all="ignore"):
            lam.append(100 * (((W @ A) / cnt).mean(1) / ((W @ Bm) / cnt).mean(1) - 1))
    lam = np.concatenate(lam); lam = lam[np.isfinite(lam)]
    return Ma, Mb, loss, float(np.percentile(lam, 90)), len(m)


if __name__ == "__main__":
    # --- 1) проверка собственного пересчёта КЛ1/КЛ4 на KAL-файлах
    for name, raw, kfile, kind, h in [
        ("LGBU5 KL1 h5", "T3/T3c5.U5.h5.s%d.parquet", "KAL/KAL.LGBU5.KL1.dev.h5.parquet", "KL1", 5),
        ("LGB KL4 h5", "T3/T3-FULL.h5.s%d.parquet", "KAL/KAL.LGB.KL4.dev.h5.parquet", "KL4", 5),
    ]:
        k = rd(kfile)
        tp = tp_panel(h)
        sc = [c for c in k.columns if c.startswith("f_s")]
        mx = 0.0
        for i, c in enumerate(sc):
            seed = [42, 43, 44][i]
            d = rd(raw % seed)
            if "tp" not in d:
                d = d.merge(tp.rename("tp").reset_index(), on=["date", "ticker"], how="left")
            mine = calibrate(d.dropna(subset=["tp"]), kind).set_index(["date", "ticker"])["fc"]
            ref = k.set_index(["date", "ticker"])[c]
            j = mine.index.intersection(ref.index)
            mx = max(mx, float(np.max(np.abs(mine.loc[j] / ref.loc[j] - 1))))
            print(name, c, "общих ключей", len(j), "из", len(ref), "max|rel diff|", float(np.max(np.abs(mine.loc[j] / ref.loc[j] - 1))))
    sys.stdout.flush()
