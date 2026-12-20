import numpy as np
from roles3 import drive,select
from daily3 import take


def process(f,s):
    if f.init:
        s.update(A=None,B=None,D=None)
    if s['A'] is not None:
        j = s['A']
        if s['active'][j] and not f.active[j]:
            s['A'] = None
    s['active'] = f.active
    if s['B'] is not None:
        j = s['B']
        rivals = s['pair']
        rel = f.close/s['base']
        if f.fresh[j] and (f.fresh[rivals]&(rel[rivals]>rel[j])).any():
            s['B'] = None
    if not f.meeting:
        return {}
    out = {'C':f.target}
    u = f.previous['H']
    common = u&f.target
    ids = np.arange(len(u))
    if u.sum()==f.target.sum()==3 and common.sum()==1:
        j = np.flatnonzero(common)[0]
        s['A'] = s['D'] = j
        old = s['old']
        s['B'] = None
        if old.lead is not None and old.lead!=f.lead:
            rivals = np.array([old.lead,f.lead])
            if f.fresh[rivals].all():
                s.update(B=j,pair=rivals,base=f.close)
        perf = f.close/old.close
        if not (old.fresh[u]&f.fresh[u]).all() or perf[j]<perf[u].max():
            out['C'] = take(f,ids!=j)
    s['old'] = f
    for k in 'ABD':
        out[k] = f.target if s[k] is None else select(f,ids==s[k])
    return out


def schedule(d):
    return drive(d,'ABCD',process)
