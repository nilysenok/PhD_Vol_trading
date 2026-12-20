import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    from daily3 import frame
    buy = (fills[-9:]>0).any(0)
    tryout = buy|p.denied[-9:].any(0)|p.expired[-9:].any(0)
    flags = {'buy':buy,'try':tryout,'send':(p.orders[-9:]>0).any(0)}
    for name,value in flags.items():
        s[name] = (s.get(name,np.zeros_like(old))|value)&old
    outside = old&~p.base
    prior = old&~p.prev
    waiting = ~h&~s['buy' if key=='D' else 'send' if key=='E' else 'try']
    protect = outside&waiting
    if key in 'BI':
        near = np.isin(np.arange(len(old)),p.first[:3])
        if key=='B':
            near |= np.isin(np.arange(len(old)),frame(d,i-1).first[:4])
        protect &= near
    if key=='G' and p.meeting:
        protect &= ~prior
    if key in 'CFJ':
        yes = ~p.pending if key=='F' else p.pending.copy()
        if key!='J':
            yes |= prior
        protect &= yes
    if not p.meeting and not (outside&~protect).any():
        return
    trace[protect] = 1
    trace[outside&~protect] = 2
    trace[protect&p.pending] = 3
    team = protect.copy()
    order = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
    candidates = order[p.base[order]]
    if not p.meeting:
        candidates = np.r_[candidates[old[candidates]],candidates[~old[candidates]]]
    team[candidates[:3-team.sum()]] = True
    for name in flags:
        s[name] &= team
    return team
