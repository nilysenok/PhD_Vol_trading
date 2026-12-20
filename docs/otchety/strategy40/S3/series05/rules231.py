import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        return p.base
    if key=='D':
        return take(p)
    from daily3 import frame
    q = frame(d,i-1)
    a,b = q.first[:3],p.first[:3]
    if len(a)<3 or len(b)<3 or not (q.valid[b].all() and p.valid[a].all()):
        return
    new = np.setdiff1d(b,a)
    if len(new)!=1:
        return
    j = new[0]
    if old[j] or not p.passed[j]:
        return
    y = np.setdiff1d(a,b)[0]
    def wins(k):
        return p.x[j]>q.x[k] or (p.x[j]==q.x[k] and j<k)
    def trial(flags):
        z = q.x.copy()
        z[flags] = p.x[flags]
        leaders = np.argsort(-np.where(q.valid,z,-np.inf),kind='stable')[:3]
        return j in leaders
    above = p.x[j]>q.x[j]
    below = p.x[y]<q.x[y]
    if key in 'AG':
        yes = above and wins(a[-1] if key=='A' else y)
    elif key in 'BI':
        yes = below and (q.x[j]>p.x[y] or (q.x[j]==p.x[y] and j<y)) and (not above or key=='I')
    elif key in 'CJ':
        yes = above and below and (key=='J' or (not wins(a[-1]) and not trial([y]) and trial([y,j])))
    else:
        yes = True
    if not yes:
        trace[j] = 4
        return
    trace[j],trace[y] = 1,2
    team = take(p)
    if key=='F' and p.passed[a[-1]] and not team[a[-1]]:
        if team.sum()==3:
            team[b[-1]] = False
        team[a[-1]] = True
    return team
