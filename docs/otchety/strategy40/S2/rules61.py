"""Common shock. Disjoint paths A/B and a synchronous leave-one-out market C."""
from dataclasses import replace
import numpy as np
from book import Rule, shock


def outside(series, complete):
    other = np.full_like(series, np.nan)
    for j in range(series.shape[1]):
        valid = complete.copy()
        valid[:, j] = False
        ok = valid.sum(axis=1) >= 12
        other[ok, j] = np.nanmedian(np.where(valid[ok],series[ok],np.nan), axis=1)
    return other


def rules(p):
    ref = p.open[:, :, 4]
    c, middle, last = (p.close[:, :, k] for k in (4,5,6))
    x, s, event = shock(ref, c)
    complete = p.present[:, :, 4:7].all(axis=2)
    m = outside(x, complete)
    n = outside(np.log(last/c), complete)
    event &= p.present[:, :, 1:7].all(axis=2) & np.isfinite(m) & (last < np.sqrt(c*ref))
    u, v = np.log(middle/c), np.log(last/middle)
    lower = p.low[:, :, 1:4].min(axis=2)
    upper = p.high[:, :, 1:4].max(axis=2)
    d = Rule(ref, x, s, event, event, np.full_like(c, np.inf), c, 7)
    a = (u < 0) & (v > u) & (v <= 0)
    b = (c < lower) & (last >= lower) & (last <= upper)
    local = ((x-m < -2*s) & (abs(n) <= .25*s)
             & (np.log(last/ref)-m-n < .5*(x-m)))
    return {k: replace(d, accept=event & z) for k,z in zip('ABCD',(a,b,local,event))}


PAIRS = [(k,'D',0.) for k in 'ABC']
GROUPS = [('A','B','C','D')]
