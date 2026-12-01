"""REB: DM-тест на D_t по STAT/STAT_CARD.md (определения), собственная реализация."""
import math

import numpy as np
import pandas as pd
from scipy import stats

import reb_lib as L


def dseries(lf_new, lf_base, n_tick=17):
    """D_t = sum_i (loss_b - loss_a)/(17 n_i) на общих ключах (дата, бумага)."""
    a = lf_new.set_index(["date", "ticker"])["loss"]
    b = lf_base.set_index(["date", "ticker"])["loss"]
    idx = a.index.intersection(b.index)
    d = (b.loc[idx] - a.loc[idx]).rename("d").reset_index()
    n_i = d.groupby("ticker")["d"].transform("size")
    if d["ticker"].nunique() != n_tick:
        raise ValueError("бумаг не 17")
    d["z"] = d["d"] / (n_tick * n_i)
    s = d.groupby("date")["z"].sum().sort_index()
    return s, len(idx)


def dm_hln(D, h):
    D = np.asarray(D, dtype="float64")
    T = len(D)
    dbar = float(D.mean())
    L_ = h - 1 + int(math.ceil(4.0 * (T / 100.0) ** (2.0 / 9.0)))
    x = D - dbar
    g0 = float(np.dot(x, x) / T)
    lrv = g0
    for k in range(1, L_ + 1):
        gk = float(np.dot(x[k:], x[:-k]) / T)
        lrv += 2.0 * (1.0 - k / (L_ + 1.0)) * gk
    dm = dbar / math.sqrt(lrv / T)
    corr = math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dms = dm * corr
    p1 = float(stats.t.sf(dms, T - 1))
    return {"T": T, "lag": L_, "dbar": dbar, "dm": dm, "dm_hln": dms, "p1": p1}


def holm(ps, m):
    """Холм с m = объявленное число гипотез семейства; ps — словарь ключ->p."""
    items = sorted(ps.items(), key=lambda kv: kv[1])
    out = {}
    run = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        run = max(run, adj)
        out[k] = run
    return out


def boot_p(D, h, B=9999, seed=2811):
    """Стационарный блочный бутстрап Политиса–Романо (циркулярный), средняя длина блока max(22, 2h);
    p = (1 + #{D*bar - Dbar >= Dbar}) / (B + 1)."""
    D = np.asarray(D, dtype="float64")
    T = len(D)
    m = float(max(22, 2 * h))
    rng = np.random.default_rng(seed)
    dbar = D.mean()
    cnt = 0
    chunk = 500
    done = 0
    while done < B:
        nb = min(chunk, B - done)
        start = rng.integers(0, T, size=(nb, T))
        restart = rng.random(size=(nb, T)) < (1.0 / m)
        restart[:, 0] = True
        idx = np.empty((nb, T), dtype=np.int64)
        cur = start[:, 0].copy()
        idx[:, 0] = cur
        for t in range(1, T):
            cur = np.where(restart[:, t], start[:, t], (cur + 1) % T)
            idx[:, t] = cur
        means = D[idx].mean(axis=1)
        cnt += int(np.sum(means - dbar >= dbar))
        done += nb
    return (1.0 + cnt) / (B + 1.0)


def status(p_holm, p_boot, alpha=0.05):
    a = p_holm < alpha
    b = p_boot < alpha
    if a and b:
        return "подтверждена"
    if a or b:
        return "частично"
    return "не подтверждена"
