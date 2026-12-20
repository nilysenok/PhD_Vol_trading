"""One elective interruption per joined episode of k and H. Array implementation."""
import numpy as np


def apply(d,p,key,state,old,held,fills,trace,entry,recover):
    if p.init:
        return p.base
    i = p.day
    team = p.base.copy()
    letter = 'ABCABCABC'['ABCDEFGIJ'.index(key)]
    k = d['hour_k'][:i].reshape(-1,17)
    off = ~p.base|~k[-9:].all(0)
    for j in list(state):
        if off[j]:
            if state[j] is not None:
                trace[j] = 4
            del state[j]
            continue
        if state[j] is None:
            continue
        rec = state[j]
        team[j] = False
        if 'sale' not in rec:
            at = np.flatnonzero(fills[-9:,j]<0)
            if not len(at):
                continue
            assert len(at)==1 and not held[-1,j]
            rec['sale'] = (i-1)*9+at[0]
            trace[j] = 2
        if key in 'DEF' or (key in 'ABC' and
                recover(d,p,letter,j,rec['sale'],rec['data'])):
            state[j] = None
            team[j] = True
            trace[j] = 3
    for j in np.flatnonzero(p.base&old&held[-1].astype(bool)&k[-1]):
        if j in state:
            continue
        buy = np.flatnonzero(fills[:,j]>0)[-1]
        if not k[buy:,j].all():
            continue
        meta = entry(d,p,letter,j,buy,held,fills)
        if meta is not None:
            team[j] = False
            trace[j] = 1
            state[j] = dict(data=meta)
    return team if p.meeting or np.any(team!=old) else None
