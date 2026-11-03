"""Round3 diagnostic moments and safe DM; does not read any data."""
import numpy as np
import pandas as pd
from scipy import stats

from ftp_stats import nw_var


def dm_moments(moment, h):
    x = np.asarray(moment, float)
    if len(x) <= h:
        return dict(t=np.nan, p=np.nan, n=len(x), status='insufficient_days')
    if np.all(x == 0):
        return dict(t=0.0, p=0.5, n=len(x), status='identical')
    v = nw_var(x, h-1)
    if not np.isfinite(v) or v <= 0:
        return dict(t=np.nan, p=np.nan, n=len(x), status='invalid_variance')
    t = float(np.mean(x) / np.sqrt(v))
    return dict(t=t, p=float(stats.norm.sf(t)), n=len(x), status='ok')


def hac_cov(x, lag):
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    z = x-x.mean(axis=0)
    v = z.T @ z/n
    for k in range(1, lag+1):
        g = z[k:].T @ z[:-k]/n
        v += (1-k/(lag+1))*(g+g.T)
    return (v+v.T)/2


def gw_moments(moments, h):
    x = np.asarray(moments, float)
    if x.ndim == 1:
        x = x[:, None]
    n, k = x.shape
    if n <= max(h, k):
        return dict(W=np.nan, p=np.nan, rank=0, n=n, status='insufficient_days')
    if np.all(x == 0):
        return dict(W=0.0, p=1.0, rank=0, n=n, status='identical')
    v = hac_cov(x, h-1)
    rank = int(np.linalg.matrix_rank(v, tol=np.linalg.norm(v, 2)*1e-10))
    if rank == 0:
        return dict(W=np.nan, p=np.nan, rank=rank, n=n, status='invalid_variance')
    mean = x.mean(axis=0)
    w = max(0.0, float(n * mean @ np.linalg.pinv(v, rcond=1e-10) @ mean))
    return dict(W=w, p=float(stats.chi2.sf(w, rank)), rank=rank, n=n,
                status='ok' if rank == k else 'reduced_rank')


def regime_features(a):
    a = a.sort_values(['ticker', 'date']).copy()
    def rank22(s):
        # current RV versus the22 strictly previous observed ticker dates
        return s.rolling(23, min_periods=23).apply(lambda z: np.mean(z[:-1] <= z[-1]), raw=True)
    a['rv_rank22'] = a.groupby('ticker').rv.transform(rank22)
    a['tercile'] = np.minimum(np.floor(a.rv_rank22*3)+1, 3)
    assert a.groupby('date').close_RVI.nunique().max() <= 1
    rvi = a.groupby('date').close_RVI.first().sort_index()
    med = rvi.expanding(min_periods=22).median().shift(1)
    high = (rvi > med).where(rvi.notna() & med.notna())
    a['rvi_high'] = a.date.map(high)
    return a[['date', 'ticker', 'rv_rank22', 'tercile', 'rvi_high']]


def daily_moments(d, losses, instruments):
    z = np.asarray(instruments, float)
    if z.ndim == 1:
        z = z[:, None]
    return pd.DataFrame(z*np.asarray(losses)[:, None], index=d.date).groupby(level=0).mean().sort_index().values


def holm3(p):
    """Three hypotheses including closed horizons (p=1)."""
    p = np.asarray(p, float)
    assert len(p) == 3 and np.isfinite(p).all()
    order = np.argsort(p, kind='stable')
    adjusted = np.minimum(1.0, np.maximum.accumulate(p[order]*np.arange(3, 0, -1)))
    out = np.empty(3)
    out[order] = adjusted
    return out
