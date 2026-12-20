import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win

EPS = 1e-12


def residual(x,y):
    # Prior 45 observations in every complete 46-session window.
    u = win(x,46)
    m = win(y,46,axis=0).swapaxes(1,2)
    valid = np.isfinite(u).all(1)&np.isfinite(m).all((1,2))
    z = m[valid]
    centered = z-z[:,:45].mean(1,keepdims=True)
    cov = np.einsum('ijk,ijl->ikl',centered[:,:45],centered[:,:45])
    val,vec = np.linalg.eigh(cov)
    live = val[:,-1]>EPS
    if y.shape[1]>1:
        live &= val[:,-1]-val[:,-2]>EPS
    f = np.einsum('ijk,ik->ij',centered,vec[:,:,-1])
    target = u[valid,:45]
    num = (f[:,:45]*(target-target.mean(1,keepdims=True))).sum(1)
    ids = np.flatnonzero(valid)[live]+45
    r = np.full_like(x,np.nan)
    r[ids] = x[ids]-f[live,-1]*num[live]/val[live,-1]
    return r


def signals(c,j,idx,aligned):
    price = np.where(np.isfinite(c).reshape(-1,9,17).all(1),np.log(c[8::9]),np.nan)
    changes = np.diff(price,axis=0,prepend=np.nan)
    y = np.delete(np.vstack([np.full(17,np.nan),changes[:-1]]),j,axis=1)
    x = changes[:,j]
    market = np.diff(np.log(np.where(aligned,idx,np.nan)),prepend=np.nan)
    common = np.isfinite(y).all(1)&np.isfinite(market)&np.isfinite(x)
    x = np.where(common,x,np.nan)
    t = np.flatnonzero(win(common,10).all(1))+9
    windows = win(x,10)[t-9]
    own = windows.sum(1)
    ra,rb = residual(x,y),residual(x,market[:,None])
    dates = np.flatnonzero(win(np.isfinite(ra+rb),5).all(1))+4
    s = win(x,5)[dates-4].sum(1)
    out = {}
    for suffix in ('','2'):
        b = market if suffix else np.median(y,axis=1)
        gap = windows-win(b,10)[t-9]
        run = np.cumsum(gap[:,::-1],axis=1)
        out['A'+suffix] = t*9+8,(run.min(1)>EPS)&(own>EPS),run.max(1) < -EPS
        raw = np.cumsum(windows[:,::-1],axis=1)
        basket = market if suffix else y.mean(1)
        excess = own-win(basket,10)[t-9].sum(1)
        out['B'+suffix] = t*9+8,(raw.min(1)>EPS)&(excess>EPS),raw.max(1) < -EPS
        r = win(rb if suffix else ra,5)[dates-4].sum(1)
        out['C'+suffix] = dates*9+8,(r>EPS)&(s>EPS),(r < -EPS)|(s < -EPS)
    return out
