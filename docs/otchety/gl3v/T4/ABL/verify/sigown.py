"""Собственная реализация значимости (131): D_t по М17, DM-HLN (Бартлетт, лаг h−1+⌈4(T/100)^{2/9}⌉), стационарный блочный бутстрап (seed 2811, B=9999, блок max(22,2h)), Холм m=9."""
from __future__ import annotations

import csv
import math

import numpy as np
import pandas as pd
from scipy import stats as sps

MODELS = ("HAR-J", "XGBoost", "LightGBM")
HYP = {"H1.4": "HAR-J", "H1.5": "XGBoost", "H1.6": "LightGBM"}
ZCSV = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v/docs/otchety/gl3v/STAT/R10_ZNACH.csv"
SEED, B_MAIN = 2811, 9999


def qlike(y, lnf):
    r = np.asarray(y, float) / np.exp(np.asarray(lnf, float))
    return r - np.log(r) - 1.0


def pair_table(var: pd.DataFrame, base_frames: list) -> pd.DataFrame:
    """var, base_frames[i]: date, ticker, rv, f. Общие ключи (rv > 0), годы дат 2017–2025; a — потеря варианта, b — среднее потерь зёрен базы."""
    def prep(d):
        d = d[d["rv"] > 0].copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d[d["date"].dt.year.between(2017, 2025)]
        return d.set_index(["date", "ticker"]).sort_index()
    v = prep(var)
    bs = [prep(b) for b in base_frames]
    idx = v.index
    for b in bs:
        idx = idx.intersection(b.index)
    out = pd.DataFrame(index=idx)
    out["rv"] = v.loc[idx, "rv"].to_numpy(float)
    out["a"] = qlike(out["rv"], np.log(v.loc[idx, "f"].to_numpy(float)))
    out["b"] = np.mean([qlike(out["rv"], np.log(b.loc[idx, "f"].to_numpy(float))) for b in bs], axis=0)
    out = out.reset_index()
    out["year"] = out["date"].dt.year
    return out


def m17_of(L, col):
    return float(L.groupby("ticker")[col].mean().mean())


def d_series(L):
    n = L.groupby("ticker")["a"].transform("size").to_numpy(float)
    z = (L["b"].to_numpy(float) - L["a"].to_numpy(float)) / (17.0 * n)
    return pd.Series(z, index=L["date"].to_numpy()).groupby(level=0).sum().sort_index()


def dm(D, h):
    D = np.asarray(D, float)
    T = len(D)
    lag = h - 1 + math.ceil(4 * (T / 100.0) ** (2.0 / 9.0))
    xc = D - D.mean()
    v = float(xc @ xc) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(xc[k:] @ xc[:-k]) / T
    if not v > 0:
        return 1.0
    stat = D.mean() / math.sqrt(v / T) * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(sps.t.sf(stat, T - 1))


def holm(p, m):
    p = np.asarray(p, float)
    o = np.argsort(p, kind="stable")
    adj = np.minimum(1.0, (m - np.arange(len(p))) * p[o])
    adj = np.maximum.accumulate(adj)
    out = np.empty(len(p))
    out[o] = adj
    return out


def boot_p(L, h, B=B_MAIN, seed=SEED, chunk=500):
    dates = np.sort(L["date"].unique())
    D = d_series(L).to_numpy()
    T, obs = len(D), float(np.mean(D))
    blk = max(22, 2 * h)
    rng = np.random.default_rng(seed)
    pos = np.arange(T)
    out = []
    for s in range(0, B, chunk):
        c = min(chunk, B - s)
        new = rng.random((c, T)) < 1.0 / blk
        new[:, 0] = True
        start = rng.integers(0, T, size=(c, T))
        last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
        idx = (np.take_along_axis(start, last, axis=1) + (pos - last)) % T
        W = np.stack([np.bincount(r, minlength=T) for r in idx]).astype(float)
        out.append((W @ D) / T)
    ds = np.concatenate(out)
    return (1.0 + float(np.sum(ds - obs >= obs))) / (len(ds) + 1.0)


def family_rows():
    out = {}
    with open(ZCSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Окно"] == "full" and r["Семейство"].startswith("точная"):
                out[(int(r["h"]), HYP[r["Гипотеза"]])] = dict(p_full=float(r["p (односторонний)"].replace(",", ".")), p_oos=float(r["p, 2022–2025"].replace(",", ".")),
                                                              m17_base=float(r["М17 базы"].replace(",", ".")))
    assert len(out) == 9
    return out


def holm9(fam, h, pf, po):
    keys = [(hh, m) for hh in (1, 5, 22) for m in MODELS]
    def adj(key, new):
        p = [new[m] if hh == h else fam[(hh, m)][key] for hh, m in keys]
        a = holm(p, 9)
        return {m: float(a[keys.index((h, m))]) for m in MODELS}
    return adj("p_full", pf), adj("p_oos", po)


def evaluate(h, var_df, tp_keys, bases: dict, fam):
    """var_df: date, ticker, rv, f; tp_keys — MultiIndex (date, ticker) окна 2022–2025; bases: {модель: [кадры]}."""
    strongest = min(MODELS, key=lambda m: fam[(h, m)]["m17_base"])
    res = {}
    for m in MODELS:
        L = pair_table(var_df, bases[m])
        Lo = L[pd.MultiIndex.from_frame(L[["date", "ticker"]]).isin(tp_keys)]
        res[m] = dict(p=dm(d_series(L).to_numpy(), h), p_oos=dm(d_series(Lo).to_numpy(), h), m17=m17_of(L, "a"), m17_base=m17_of(L, "b"), m17_oos=m17_of(Lo, "a"))
        if m == strongest:
            res[m]["p_boot"] = boot_p(L, h)
    hf, ho = holm9(fam, h, {m: res[m]["p"] for m in MODELS}, {m: res[m]["p_oos"] for m in MODELS})
    for m in MODELS:
        res[m]["p_holm"], res[m]["p_holm_oos"] = hf[m], ho[m]
    s = res[strongest]
    full_yes = bool(s["p_holm"] < 0.05 and s["p_boot"] < 0.05)
    return dict(strongest=strongest, by_base=res, full_yes=full_yes, oos_yes=bool(s["p_holm_oos"] < 0.05), p_holm=s["p_holm"], p_boot=s["p_boot"], p_holm_oos=s["p_holm_oos"], m17=s["m17"], m17_oos=s["m17_oos"])
