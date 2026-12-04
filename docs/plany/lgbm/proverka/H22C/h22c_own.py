"""Независимая реализация слоёв H22-8 (потолок), H22-9 (календарь), S4 и ансамблей H22-11/12 по тексту карточек.
Без импорта lgbm_h22a / lgbm_h22c / diag. S3 берётся из своего прежнего кода h22a_own (проверен в В3-PROV-H22A).
Только dev: все входы обрезаются по date <= 2021-12-31 при чтении; full не открывается."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22A")
import h22a_own as O  # noqa: E402

CUT = O.CUT
ROOT = O.ROOT
H = 22
GB = [np.inf, 4.0, 3.0, 2.5, 2.0, 1.75, 1.5, 1.25]
GG = [0.0, 0.5, 1.0]
CATS = ["expm", "expq", "sat", "wd0", "wd1", "wd2", "wd3", "wd4"]
SEEDS = (42, 43, 44)
LN2 = np.log(2.0)


def market(P, minx=12):
    """По рыночным датам: x, s5, s22, L504, mx66/mx126, dev. Окна — вперёд-назад строго по дням <= d (циклы по индексу)."""
    q = P[P["rv"] > 0].assign(l=lambda t: np.log(t["rv"]))
    g = q.groupby("date")["l"].agg(["mean", "size"]).sort_index()
    x = g["mean"].to_numpy(float).copy()
    x[g["size"].to_numpy() < minx] = np.nan
    n = len(x)
    X = {k: np.full(n, np.nan) for k in ("s5", "s22", "L504", "mx66", "mx126", "dev")}
    for i in range(n):
        if i >= 4 and np.isfinite(x[i - 4: i + 1]).all():
            X["s5"][i] = x[i - 4: i + 1].mean()
        if i >= 21 and np.isfinite(x[i - 21: i + 1]).all():
            X["s22"][i] = x[i - 21: i + 1].mean()
        w = x[max(0, i - 503): i + 1]
        w = w[np.isfinite(w)]
        if len(w) >= 126:
            X["L504"][i] = w.mean()
        if i >= 22 and np.isfinite(x[i - 22: i]).all() and np.isfinite(x[i]):
            X["dev"][i] = x[i] - x[i - 22: i].mean()
    for m in (66, 126):
        for i in range(n):
            w = X["s5"][max(0, i - m + 1): i + 1]
            if i >= m - 1 and np.isfinite(w).all():
                X[f"mx{m}"][i] = w.max()
    out = pd.DataFrame(X, index=g.index)
    out["x"] = x
    return out


def regime(X, k=2.0, mem=66, shift=0):
    """Затухание: mx_mem − L504 > ln k и s5 − L504 ≤ ln k (по датам ≤ d). shift — контроль (ряды сдвинуты назад на shift дат)."""
    lk = np.log(k)
    c = lambda col: X[col].shift(shift)  # noqa: E731
    return (((c(f"mx{mem}") - c("L504")) > lk) & ((c("s5") - c("L504")) <= lk)).to_numpy()


def rows(D, X, vec):
    """Ряд по рыночной дате → строки кадра D."""
    return pd.Series(vec, index=X.index).reindex(pd.DatetimeIndex(D["date"])).to_numpy()


def _shift(f, sh):
    return np.where(sh != 0.0, np.exp(np.log(f) + sh), f)


def cap(D, f, on, lev, beta):
    lf = np.log(f)
    mk = pd.Series(lf).groupby(D["date"].to_numpy()).transform("mean").to_numpy()
    use = on & np.isfinite(lev)
    new = np.where(use, np.minimum(mk, np.log(beta) + lev) if np.isfinite(beta) else mk, mk)
    return _shift(f, np.where(use, new - mk, 0.0))


def cap_pit(D, f, on, lev):
    b = O.pit_pick(D, lambda v: cap(D, f, on, lev, v), GB)
    out = f.copy()
    for v in GB:
        m = b == v
        if m.any() and np.isfinite(v):
            out[m] = cap(D, f, on, lev, v)[m]
    return out, b


def read_days():
    d = pd.read_csv(ROOT + "data/calendar/torgovye_dni_moex.csv", parse_dates=["date"])
    return d[d["date"] <= CUT]["date"].reset_index(drop=True)


def cat_of(ts):
    """Категория даты: суббота/воскр. — sat; третий четверг марта/июня/сентября/декабря — expq; другой третий четверг — expm; иначе день недели."""
    ts = pd.DatetimeIndex(ts)
    dow, day, mon = np.asarray(ts.dayofweek), np.asarray(ts.day), np.asarray(ts.month)
    third = (dow == 3) & (day >= 15) & (day <= 21)
    return np.where(dow >= 5, 2, np.where(third & np.isin(mon, (3, 6, 9, 12)), 1, np.where(third, 0, 3 + np.minimum(dow, 4)))).astype(int)


def calendar_coef(X, dates_u, days):
    """M[d, cat] — PIT-коэффициент (даты j <= d, расширяющееся окно, >= 3 дат категории); tcat[d] — категория t⁺ по календарю, видимому на d (год Y виден с 1.1.Y)."""
    xi = X.index
    cj = cat_of(xi)
    dev = X["dev"].to_numpy()
    ok = np.isfinite(dev)
    M = np.zeros((len(dates_u), 8))
    tcat = np.full(len(dates_u), -1)
    dnp = days.to_numpy("datetime64[ns]")
    for r, d in enumerate(dates_u):
        pos = int(np.searchsorted(xi.to_numpy("datetime64[ns]"), d, side="right"))
        m = ok[:pos]
        if m.any():
            tot = dev[:pos][m].mean()
            for c in range(8):
                s = m & (cj[:pos] == c)
                if s.sum() >= 3:
                    M[r, c] = dev[:pos][s].mean() - tot
        vis = dnp[pd.DatetimeIndex(days).year <= pd.Timestamp(d).year]
        i = int(np.searchsorted(vis, d))
        if i < len(vis) and vis[i] == d and i + H < len(vis):
            tcat[r] = int(cat_of([pd.Timestamp(vis[i + H])])[0])
    return M, tcat


def coef_rows(D, dates_u, M, tcat, perm=None):
    t = tcat if perm is None else np.where(tcat >= 0, perm[np.maximum(tcat, 0)], -1)
    c = np.where(t >= 0, M[np.arange(len(M)), np.maximum(t, 0)], 0.0)
    return c[np.searchsorted(dates_u, D["date"].to_numpy("datetime64[ns]"))]


def cal_apply(f, coef, g):
    return _shift(f, np.asarray(g, float) * coef)


def cal_pit(D, f, coef):
    g = O.pit_pick(D, lambda v: cal_apply(f, coef, v), GG)
    return cal_apply(f, coef, g), g


class W:
    """Контекст: кадр D, рыночные ряды, календарь."""

    def __init__(self, P=None, F3=None):
        self.P = O.read_panel() if P is None else P
        F3 = O.read_f("T3c3.F3.h22.s0.parquet") if F3 is None else F3
        self.D = O.prep(O.frame(self.P, F3))
        self.X = market(self.P)
        self.days = read_days()
        self.du = np.sort(self.D["date"].unique())
        self.M, self.tcat = calendar_coef(self.X, self.du, self.days)
        self.coef = coef_rows(self.D, self.du, self.M, self.tcat)
        self.perm = np.random.default_rng(0).permutation(8)
        self.coef_p = coef_rows(self.D, self.du, self.M, self.tcat, self.perm)

    def s3(self, f):
        return O.S3(self.D, f)[0]

    def cap(self, f, k=2.0, mem=66, lev="L504", shift=0, always=False):
        on = np.ones(len(f), bool) if always else np.nan_to_num(rows(self.D, self.X, regime(self.X, k, mem, shift).astype(float))).astype(bool)
        return cap_pit(self.D, f, on, rows(self.D, self.X, self.X[lev].to_numpy()))[0]

    def cal(self, f, g=None, perm=False):
        c = self.coef_p if perm else self.coef
        return cal_pit(self.D, f, c)[0] if g is None else cal_apply(f, c, g)

    def s4(self, s3, **kw):
        return self.cal(self.cap(s3, **kw))

    def level_ctrl(self, pre):
        f3 = self.D["f"].to_numpy() if "f" in self.D else self.D["f3"].to_numpy()
        g = pd.Series(np.log(pre / f3)).groupby(self.D["date"].to_numpy()).mean().sort_index()
        c = g.expanding().mean().shift(1).where(np.arange(len(g)) >= 22, 0.0).fillna(0.0)
        return _shift(f3, c.to_numpy()[np.searchsorted(self.du, self.D["date"].to_numpy("datetime64[ns]"))])


def gmix(a, b, w):
    return np.array(a, float) if w == 0 else np.exp((1 - w) * np.log(a) + w * np.log(b))


def own_lrv(x, lag):
    v = np.var(x, ddof=1)
    for k in range(1, lag + 1):
        a, b = x[k:], x[:-k]
        v += 2 * (1 - k / (lag + 1)) * np.sum((a - a.mean()) * (b - b.mean())) / (len(a) - 1)
    return v


def dm_p1(D, fb, fc, lag=21, mask=None):
    from scipy.stats import norm
    y = D["rv"].to_numpy()
    s = pd.Series(O.ql(y, fb) - O.ql(y, fc))
    if mask is not None:
        s, dd = s[mask], D["date"].to_numpy()[mask]
    else:
        dd = D["date"].to_numpy()
    d = s.groupby(dd).mean().sort_index().to_numpy()
    return float(norm.sf(d.mean() / np.sqrt(own_lrv(d, lag) / len(d))))


def metrics(D, fb, fc, mask=None):
    """М17 (среднее по бумагам от QLIKE бумаги), эффект %, годы, бумаги, p DM (NW 21, односторонний). mask — подвыборка строк."""
    y = D["rv"].to_numpy()
    X = pd.DataFrame({"t": D["ticker"], "yr": D["date"].dt.year, "b": O.ql(y, fb), "c": O.ql(y, fc)})
    if mask is not None:
        X = X[mask]
    tb, tc = X.groupby("t")["b"].mean(), X.groupby("t")["c"].mean()
    yb, yc = X.groupby("yr")["b"].mean(), X.groupby("yr")["c"].mean()
    yg = (1 - yc / yb) * 100
    return dict(m17_base=tb.mean(), m17=tc.mean(), eff=(1 - tc.mean() / tb.mean()) * 100, years=int((yg > 0).sum()), worst=float(yg.min()),
                yg=[float(v) for v in yg], tick=int((tc < tb).sum()), p=dm_p1(D, fb, fc, mask=mask))


def seed_series(D, pattern, tf=None):
    idx = pd.MultiIndex.from_frame(D[["date", "ticker"]])
    out = {}
    for s in SEEDS:
        d = O.read_f(pattern.format(s))
        d = (d if tf is None else tf(d)).set_index(["date", "ticker"])["f"]
        out[s] = d.reindex(idx).to_numpy()
        assert np.isfinite(out[s]).all()
    return out
