import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    top = p.first[:3]
    if p.meeting:
        s.clear()
        if key=='D':
            return take(p,p.passed)
        team = p.base.copy()
        order = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
        owners = order[old[order]&~np.isin(order,top)]
        pool = p.first[3:]
        extra = pool[~p.passed[pool]]
        for t,j in enumerate(top[~p.passed[top]]):
            a,b = -1,-1
            if key in 'AG' and t<len(owners):
                a = owners[t]
                team[a] = True
            if key in 'CFJ' and t<len(extra):
                b = extra[t]
            if key!='G':
                s[j] = (a,b)
            trace[j] = 1
        return team
    team = old.copy()
    for j,(a,b) in list(s.items()):
        lost = key!='I' and j not in top
        step = p.passed[j] and p.valid[j]
        grant = j if step and key!='F' else -1
        if key=='E':
            eligible = top[p.passed[top]&~team[top]]
            grant = eligible[0] if len(eligible) else -1
        if grant<0 and b>=0 and p.valid[b] and p.passed[b]:
            if key=='J' or d['fresh'][i-2,b] and not d['passed'][i-2,b]:
                grant = b
        if lost or grant>=0:
            del s[j]
            if a>=0:
                team[a] = False
            if lost:
                trace[j] = 4
            else:
                team[grant] = True
                trace[j] = 2 if grant==j else 3
    if trace.any():
        return team
