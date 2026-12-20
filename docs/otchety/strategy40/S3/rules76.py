"""Log changes summed over fully observed adjacent session pairs."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win


def signals(o,h,l,c,end,div):
    full = np.isfinite(c).reshape(-1,9).all(1)
    valid = full & np.r_[False,full[:-1]]
    pay = div.reshape(-1,9).any(1)
    out = {}
    e = 1e-12
    for suffix in ('','2'):
        t = np.flatnonzero(valid if not suffix else valid&~pay)*9+8
        i = win(np.log(c[t]/o[t-8]),10).sum(1)
        g = win(np.log(o[t-8]/c[t-9]),10).sum(1)
        ts = t[9:]
        out['A'+suffix] = ts,i>e,i < -e
        out['B'+suffix] = ts,(g>e)&(i+g>e),(g < -e)|(i+g < -e)
        out['C'+suffix] = ts,(g>e)&(i>e),i+g < -e
    return out
