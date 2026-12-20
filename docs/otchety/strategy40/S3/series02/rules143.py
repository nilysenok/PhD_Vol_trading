"""Third monthly seat conditional on unchanged leading pair."""
import numpy as np


def score(d):
    x = d['hh'].round(12)
    good = d['fresh']&np.isfinite(x)&(x>0)
    def order(t):
        return sorted(np.flatnonzero(good[t]),key=lambda j:-x[t,j])
    seq = order(-1)
    lead = seq[:2]
    base = np.where(good[-1],0.,np.nan)
    base[lead] = 1.
    z = {key:base.copy() for key in 'ABCH'}
    if len(seq)<3:
        return z
    starts = np.where(~d['k'][:-1]&d['k'][1:],np.arange(1,len(x))[:,None],-1).max(0)
    known = d['k'][-1]&(starts>0)
    if known[lead].all():
        for j in seq[2:]:
            if known[j] and (abs(starts[j]-starts[lead])>5).all():
                z['A'][j] = 1.
                break
    c,f = d['c'],d['fresh']
    choice = seq[2]
    if 'B' in d['previous']:
        start = np.flatnonzero(d['month']==d['month'][-1])[0]
        prior = order(start-1)[:2]
        former = set(np.flatnonzero(d['previous']['B']))-set(prior)
        assert len(former)<=1
        if former and len(prior)==2 and not set(prior)&set(lead):
            old = former.pop()
            if old in seq[2:] and (not f[start,[old,choice]].all() or
                    c[-1,choice]*c[start,old]<=c[-1,old]*c[start,choice]):
                choice = old
    z['B'][choice] = 1.
    weak = f[-6,lead].all() and (c[-1,lead]<c[-6,lead]).all()
    for j in seq[2:]:
        if not weak or (f[-6,j] and c[-1,j]>c[-6,j]):
            z['C'][j] = 1.
            break
    return z
