import numpy as np
from daily3 import take
from daily3 import frame

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        s.clear()
        s.update(base=p.base.copy(),since=np.zeros(len(h),int),ban=np.zeros_like(h))
        return p.base
    if not s:
        return
    top = np.isin(np.arange(len(h)),p.first[:3])
    below = ~top&p.valid
    bad = below.astype(int)*2+(~p.passed&p.valid)
    v = old.copy()
    if key in 'CJ':
        ready = top if key=='J' else top&np.isin(np.arange(len(h)),frame(d,i-1).first[:3])
        s['ban'][ready|h] = False
        s['ban'][below&~h] = True
        mask = s['base']&~h&p.valid
        v[mask] = (p.passed&~s['ban'])[mask]
        trace[~v&old] = bad[~v&old]
        trace[v&~old] = 4
    elif key in 'BI':
        start = s['since']
        start[top] = 0
        start[below&(start==0)] = i
        queue = np.flatnonzero(old&(bad==3))
        if len(queue):
            first = queue[0] if key=='I' else queue[np.argmin(start[queue])]
            trace[queue] = 5
            v[first],trace[first] = False,3
    else:
        lose = old&(bad>0)
        if key in 'AG':
            lose &= ~p.passed
        if key in 'AF':
            lose &= ~h
        if key=='E':
            lose &= bad==3
        v[lose] = False
        trace[lose] = bad[lose]
    if not np.array_equal(old,v):
        return v
