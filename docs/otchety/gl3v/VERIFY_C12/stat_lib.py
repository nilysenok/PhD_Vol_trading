"""Свои реализации (42): по карточке (М17 по бумагам, совместный блочный бутстрап по датам) и «пул» (как у автора, для сопоставления)."""
import math
import numpy as np
import pandas as pd


def q_of(y, lnf):
    r = np.asarray(y, float) * np.exp(-np.asarray(lnf, float))
    return r - np.log(r) - 1.0


def m17_pt(key, lnf):
    q = pd.DataFrame({"t": key["ticker"].to_numpy(), "q": q_of(key["y"].to_numpy(float), lnf)})
    return float(q.groupby("t").q.mean().mean())


def boot_m17(key, h, l_simple, l_exact, B=2000, seed=0, block=None, level=0.9):
    """Карточка (42): относительная разность М17 (простая/точная - 1), совместный блочный бутстрап по датам (циркулярный, блок L = h-1+ceil(4(T/100)^(2/9)) или block),
    квантиль level одностороннего интервала, %."""
    y = key["y"].to_numpy(float)
    la, lb = q_of(y, l_simple), q_of(y, l_exact)
    dates = np.sort(key["date"].unique())
    T = len(dates)
    L = block or (h - 1 + math.ceil(4 * (T / 100) ** (2 / 9)))
    di = pd.Index(dates).get_indexer(key["date"])
    ut = np.unique(key["ticker"].to_numpy())
    ti = pd.Index(ut).get_indexer(key["ticker"].to_numpy())
    sa, sb, n = (np.zeros((T, len(ut))) for _ in range(3))
    np.add.at(sa, (di, ti), la)
    np.add.at(sb, (di, ti), lb)
    np.add.at(n, (di, ti), 1)
    rng = np.random.default_rng(seed)
    nb = -(-T // L)
    out = np.empty(B)
    for b in range(B):
        st = rng.integers(0, T, nb)
        idx = ((st[:, None] + np.arange(L)[None, :]) % T).ravel()[:T]
        a, bb, c = sa[idx].sum(0), sb[idx].sum(0), n[idx].sum(0)
        ok = c > 0
        out[b] = (a[ok] / c[ok]).mean() / (bb[ok] / c[ok]).mean() - 1
    return 100 * float(np.quantile(out, level)), 100 * float(np.quantile(out, 0.95))


def boot_pool(key, h, l_simple, l_exact, B=2000, seed=0):
    """Как у автора: пул наблюдений, блок max(h,10), 5-й процентиль преимущества -> верхняя граница = 95-й процентиль относительной потери."""
    y = key["y"].to_numpy(float)
    la, lb = q_of(y, l_simple), q_of(y, l_exact)
    df = pd.DataFrame({"d": key["date"].to_numpy(), "a": la, "b": lb})
    g = df.groupby("d")
    sa, sb, n = g["a"].sum().to_numpy(), g["b"].sum().to_numpy(), g["a"].size().to_numpy().astype(float)
    T, block = len(n), max(h, 10)
    rng = np.random.default_rng(seed)
    rel = np.empty(B)
    nb = -(-T // block)
    for i in range(B):
        st = rng.integers(0, T, nb)
        ix = ((st[:, None] + np.arange(block)[None, :]) % T).ravel()[:T]
        rel[i] = (sa[ix].sum() / n[ix].sum()) / (sb[ix].sum() / n[ix].sum()) - 1
    return 100 * float(np.quantile(rel, 0.95)), 100 * float(np.quantile(rel, 0.90))
