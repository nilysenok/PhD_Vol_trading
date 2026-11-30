"""VERIFY_C9: ядро проверки цикла C9 (свой код; пакеты models_v2/gl3v/t4c9, t4c7, common, stat не импортируются).

Из VERIFY_C8/v8_core.py (код предыдущего независимого проверяющего, не автора) берутся только: чтение точных версий FIX (exact_loss, kl1), DM-HLN, Холм, бутстрап.
Спецификация ступеней — тексты карточек `T4/C9/C9_CARD_h{1,5,22}.md`, `ARH9.md` разд. 3-5, 8 и докстринги модулей автора (читались как текст).
QLIKE = y/f - ln(y/f) - 1; М17 = среднее по бумагам среднего QLIKE бумаги; D1 = среднее годовых средних (год — по дате прогноза d).
"""
import hashlib
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "VERIFY_C8"))
import v8_core as C8  # noqa: E402  (код проверяющего C8)

R, G, T4, OT = C8.R, C8.G, C8.T4, C8.OT
DEV_END = pd.Timestamp("2021-12-31")
FIX = C8.FIX
PIN_LIMIT = pd.Timestamp("2026-03-02")


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bits(a):
    return np.ascontiguousarray(np.asarray(a, "<f8")).view(np.int64)


def arr_sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, "<f8")).tobytes()).hexdigest()


# ---------------- чтение входов (pickle/parquet — данные) ----------------
def load_unit(path):
    import pickle
    o = pickle.loads(Path(path).read_bytes())
    return o["u"] if "u" in o else o


def key_of(u):
    k = u["key"][["date", "ticker", "y", "tp"]].reset_index(drop=True).copy()
    k["date"], k["tp"] = pd.to_datetime(k["date"]), pd.to_datetime(k["tp"])
    return k


def c8_unit(h):
    u = load_unit(T4 / f"T4C8H{h}.unit_h{h}_O.pkl")
    return key_of(u), np.asarray(u["series"]["F"], float), u


def c8_full(h):
    d = pd.read_parquet(T4 / f"T4C8H{h}.F.full_h{h}.parquet")
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    d = d[d["date"].dt.year <= 2025].sort_values(["date", "ticker"]).reset_index(drop=True)
    return d


def join_by_date(key, okey, v, fill, by="date"):
    """Значение `v` другого горизонта на строках `key` по (date, ticker). by='tp' — запрещённый мутант (join по t+)."""
    o = pd.DataFrame({"date": okey[by].to_numpy(), "ticker": okey["ticker"].to_numpy(), "v": np.asarray(v, float)})
    assert not o.duplicated(["date", "ticker"]).any()
    m = key[["date", "ticker"]].merge(o, on=["date", "ticker"], how="left", validate="one_to_one")
    ok = ~m["v"].isna().to_numpy()
    return np.where(ok, m["v"].to_numpy(), fill), ok


# ---------------- метрики ----------------
def qlike(y, lnf):
    r = np.asarray(y, float) * np.exp(-np.asarray(lnf, float))
    return r - np.log(r) - 1.0


def codes(ticker):
    return pd.factorize(pd.Series(ticker), sort=True)[0]


def m17(tk, y, lnf):
    q = qlike(y, lnf)
    return float((np.bincount(tk, q) / np.bincount(tk)).mean())


def m17_frame(key, lnf, mask=None):
    k = key if mask is None else key[mask]
    f = lnf if mask is None else np.asarray(lnf)[mask]
    return m17(codes(k["ticker"]), k["y"].to_numpy(float), f)


def d1_frame(key, lnf, mask=None):
    k = key if mask is None else key[mask]
    f = lnf if mask is None else np.asarray(lnf)[mask]
    q = pd.Series(qlike(k["y"].to_numpy(float), f))
    return float(q.groupby(k["date"].dt.year.to_numpy()).mean().mean())


def m17_years(key, lnf):
    q = pd.DataFrame({"t": key["ticker"].to_numpy(), "yr": key["date"].dt.year.to_numpy(), "q": qlike(key["y"].to_numpy(float), lnf)})
    return q.groupby(["yr", "t"]).q.mean().groupby("yr").mean()


def per_ticker(key, lnf):
    q = pd.DataFrame({"t": key["ticker"].to_numpy(), "q": qlike(key["y"].to_numpy(float), lnf)})
    return q.groupby("t").q.mean()


def dt_card(key, base, alt):
    """D_t по STAT_CARD: sum_i (q_base - q_alt)/(N n_i) по датам; > 0 — alt лучше."""
    q0, q1 = qlike(key["y"].to_numpy(float), base), qlike(key["y"].to_numpy(float), alt)
    t = key["ticker"].to_numpy()
    n = pd.Series(t).map(pd.Series(t).value_counts()).to_numpy(float)
    nt = len(np.unique(t))
    return pd.Series((q0 - q1) / (nt * n)).groupby(key["date"].to_numpy()).sum().sort_index()


def dm(key, base, alt, h):
    D = dt_card(key, base, alt)
    hln, p1, T, L = C8.dm_hln(D, h)
    return dict(dm_hln=hln, p1=p1, T=T, L=L)


# ---------------- ступени (свой код по карточкам) ----------------
SHIFT, KAPPA = 252, 1.0 / 3.0


def order_of(tk, d):
    out = []
    for t in np.unique(tk):
        i = np.flatnonzero(tk == t)
        out.append(i[np.argsort(d[i], kind="stable")])
    return out


def shifted(x, tk, d, k=SHIFT, fill=0.0):
    x = np.asarray(x, float)
    out = np.array(np.broadcast_to(np.asarray(fill, float), x.shape))
    for i in order_of(tk, d):
        if len(i) > k:
            out[i[k:]] = x[i[:-k]]
    return out


def lev_mean(diff, tk, d, win=SHIFT, minp=60):
    out = np.zeros(len(diff))
    for i in order_of(tk, d):
        out[i] = pd.Series(np.asarray(diff, float)[i]).shift(1).rolling(win, min_periods=minp).mean().fillna(0.0).to_numpy()
    return out


def gap_class(key):
    g = (key["tp"] - key["date"]).dt.days.to_numpy()
    return np.where(g == 1, 0, np.where(g == 3, 1, 2)).astype(int)


def hg1(key, b0, cls, min_dates=252, min_n=150):
    """h1: ln HH + (u_c - u), PIT помесячно: пул — пары с t+ < начала календарного месяца строки; панель 17 бумаг; среднее ln(y/F)."""
    d = key["date"].to_numpy("datetime64[ns]")
    tp = key["tp"].to_numpy("datetime64[ns]")
    u = np.log(key["y"].to_numpy(float)) - b0
    per = d.astype("datetime64[M]")
    lcs, lca = np.zeros(len(u)), np.zeros(len(u))
    for P in np.unique(per):
        rows = per == P
        pool = tp < P.astype("datetime64[ns]")
        if len(np.unique(tp[pool])) < min_dates:
            continue
        ca = u[pool].mean()
        lca[rows] = ca
        for s in np.unique(cls):
            m = pool & (cls == s)
            lcs[rows & (cls == s)] = u[m].mean() if m.sum() >= min_n else ca
    return b0 + lcs - lca


def f5c(p5, hh):
    return (2.0 * np.asarray(p5, float) + np.asarray(hh, float)) / 3.0


def hs22(m22, p5):
    return (2.0 * np.asarray(m22, float) + np.asarray(p5, float)) / 3.0


def ladder(h, key, tk, d, b0, hh=None, p1=None, p5=None):
    if h == 1:
        cls = gap_class(key)
        return {"HG1": hg1(key, b0, cls), "HG1p": hg1(key, b0, shifted(cls, tk, d, fill=0.0).astype(int))}
    if h == 5:
        return {"F5c": f5c(b0, hh), "F5cp": f5c(b0, shifted(hh, tk, d, fill=b0)),
                "F5cL": b0 + KAPPA * lev_mean(hh - b0, tk, d), "A1": f5c(b0, p1), "A2": b0 + KAPPA * (hh - p1)}
    return {"HS22": hs22(b0, p5), "HS22p": (2.0 * b0 + shifted(p5, tk, d, fill=b0)) / 3.0, "HS22L": b0 + KAPPA * lev_mean(p5 - b0, tk, d)}


# ---------------- PIT-состояние σ и процедура R (F5cs) ----------------
def pit_state(key, tk, d, win=22, min_hist=250):
    y, tp = key["y"].to_numpy(float), key["tp"].to_numpy("datetime64[ns]")
    st = np.ones(len(y), int)
    for i in order_of(tk, d):
        o = np.argsort(tp[i], kind="stable")
        tps, ys = tp[i][o], y[i][o]
        cs = np.r_[0.0, np.cumsum(ys)]
        hi = np.searchsorted(tps, d[i], side="right")
        lo = np.maximum(hi - win, 0)
        cnt = hi - lo
        lv = np.log(np.where(cnt >= win // 2, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), np.nan))
        for j in range(min_hist, len(i)):
            past = lv[:j]
            past = past[~np.isnan(past)]
            if len(past) >= min_hist and not np.isnan(lv[j]):
                q1, q2 = np.quantile(past, [1 / 3, 2 / 3])
                st[i[j]] = 0 if lv[j] <= q1 else (2 if lv[j] > q2 else 1)
    return st


def rho(u, kap):
    lk = math.log(kap)
    body = np.exp(np.minimum(u, lk)) - u - 1.0
    tail = (kap - 1.0 - lk) + (kap - 1.0) * (u - lk)
    return np.where(u <= lk, body, tail)


def loss_grad(th, X, lnf0, lny, lam, c, m):
    u = lny - lnf0 - X @ th
    lk, v = math.log(c / m), u - math.log(m)
    r = rho(v, c / m)
    dr = np.where(v <= lk, np.exp(np.minimum(v, lk)) - 1.0, c / m - 1.0)
    return float(r.mean() + lam * np.sum(th * th)), -(X.T @ dr) / len(u) + 2.0 * lam * th


def fit_theta(X, lnf0, y, T, lam, box=(-0.2, 0.3)):
    x0 = y * np.exp(-lnf0)
    p = x0[T]
    c = float(np.quantile(p, 0.99))
    m = float(np.mean(np.minimum(p, c)))
    lny = np.log(y)
    fun = lambda th: loss_grad(th, X[T], lnf0[T], lny[T], lam, c, m)  # noqa: E731
    return minimize(fun, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", bounds=[box] * X.shape[1], options=dict(maxiter=500, ftol=1e-10)).x


def qv(y, lnf, tk):
    q = qlike(y, lnf)
    return float(np.mean([q[tk == u].mean() for u in np.unique(tk)]))


def decide(G, k=2, lams=(1e-1, 1e-2, 1e-3)):
    w = {l: sum(g < 0 for g in G[l]) for l in lams}
    ok = [l for l in lams if w[l] >= k]
    if not ok:
        return 0.0, w
    mx = max(w[l] for l in ok)
    return max(l for l in ok if w[l] == mx), w


def refit_dates(d):
    u = np.unique(d)
    ym = u.astype("datetime64[M]")
    return u[np.r_[True, ym[1:] != ym[:-1]]]


def month_fit(X, lnf0, y, d, tp, tk, D, days, h=5, lams=(1e-1, 1e-2, 1e-3), min_pool=252, nb=3, bmax=84):
    P = np.flatnonzero(tp < D)
    P = P[np.argsort(tp[P], kind="stable")]
    nd = len(np.unique(d[P]))
    out = dict(D=D, active=False, lam=0.0, won=0, theta=np.zeros(X.shape[1]), g=np.zeros(len(days)), G={x: [] for x in lams}, n_dates=nd, n_pairs=len(P))
    if nd < min_pool:
        return out
    tpP = tp[P]
    dates = np.unique(tpP)
    lb = min(bmax, len(dates) // 6)
    if len(dates) < lb * nb + 1:
        raise ValueError("blocks")
    cal = np.unique(np.concatenate([d[P], tp[P]]))
    bl = []
    for b in range(nb):
        g = dates[len(dates) - lb * (nb - b): len(dates) - lb * (nb - b - 1)]
        V = P[(tpP >= g[0]) & (tpP <= g[-1])]
        i = int(np.searchsorted(cal, tp[V].min())) - h
        bl.append((P[tpP < cal[i]], V))
    G = {x: [] for x in lams}
    for T, V in bl:
        base = qv(y[V], lnf0[V], tk[V])
        for x in lams:
            th = fit_theta(X, lnf0, y, T, x)
            G[x].append(qv(y[V], lnf0[V] + X[V] @ th, tk[V]) - base)
    lam, w = decide(G, 2, tuple(lams))
    out.update(active=True, lam=lam, won=(w[lam] if lam else 0), G=G)
    if lam > 0.0:
        th = fit_theta(X, lnf0, y, P, lam)
        out.update(theta=th, g=X[days] @ th)
    return out


def f5cs_walk(key, tk, d, tp, b0, hh, state, h=5):
    y = key["y"].to_numpy(float)
    lnf0 = f5c(b0, hh)
    z = hh - b0
    X = z[:, None] * (state[:, None] == np.arange(3)[None, :])
    refit = refit_dates(d)
    ends = list(refit[1:]) + [d.max() + np.timedelta64(1, "D")]
    out, snaps = lnf0.copy(), []
    for D, E in zip(refit, ends):
        days = np.flatnonzero((d >= D) & (d < E))
        r = month_fit(X, lnf0, y, d, tp, tk, D, days, h)
        out[days] = lnf0[days] + r["g"]
        snaps.append({k: v for k, v in r.items() if k != "g"})
    return out, snaps


# ---------------- к2 ----------------
def perm_index(n, seed, blk=22):
    starts = np.arange(0, n, blk)
    order = np.random.default_rng(seed).permutation(len(starts))
    return np.concatenate([np.arange(s, min(s + blk, n)) for s in starts[order]]) if n else np.zeros(0, int)


def perm_block(x, tk, seed, blk=22, scheme="spec"):
    x = np.asarray(x)
    out = np.empty_like(x)
    for c, t in enumerate(np.unique(tk)):
        i = np.flatnonzero(tk == t)
        sd = [seed, c] if scheme == "spec" else seed * 1000 + 17 * c + 5          # альтернативная схема seed (для устойчивости p)
        out[i] = x[i[perm_index(len(i), sd, blk)]]
    return out


def holm(p, m=9):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, p[i] * (m - r)))
        adj[i] = run
    return adj
