import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.raw=key
    p.levels=s.setdefault('last',{})
    for q in set(p.levels):
        if q not in p.base or False in d['hour_k'][p.day-1,:,q]:
            p.levels.pop(q)
    p.allowed=[]
    policy=dict(zip('DEF','ABC')).get(key,key)
    out=act(d,p,policy,s,old,held,fills,why,trigger,ready)
    if key=='A':
        for q in p.base:
            if why[q]==3:
                del s['blocks'][q]
                p.levels[q]=p.day-1
    return out


from daily3 import view


def trigger(d,p,kind,j,at,held,fills):
    y=p.day-1
    if kind=='C':
        lead=p.lead
        if lead is not None and lead!=view(d,y).lead and j in p.first and p.x[lead]>p.x[j]:
            return lead
        return
    def close(t,q=j):
        return np.round(d['c'][t,q],12)
    if not d['fresh'][y,j]:
        return
    t=at//9
    if kind=='A':
        if j in p.levels:
            if close(y)<close(p.levels[j]):
                return 'stop'
            return
        idx=np.nonzero(p.orders[:at,j]>0)[0][-1]
        assert idx+d['entry_delay']+(idx%9<8)==at
        price=np.round(d['hour_c'][divmod(idx,9)][j],12)
        if t==y or not d['fresh'][y-1,j] or not close(y)<=price<close(y-1):
            return
    else:
        owners=np.nonzero(held[-1])[0]
        if len(owners)!=3:
            return
        if any(not (d['fresh'][y,q] and d['fresh'][y-1,q] and close(y,q)<close(y-1,q)) for q in owners):
            return
        paid=np.round(d['hour_o'][divmod(at,9)][j],12)
        last=next((close(u) for u in range(y-1,t-1,-1) if d['fresh'][u,j] and close(u)>paid),None)
        if last is None or close(y)>=last:
            return
    return max(close(u) for u in range(t,p.day) if d['fresh'][u,j])


def ready(d,p,kind,j,at,mark):
    if kind=='C':
        for t in range(at//9,p.day):
            q=view(d,t+1)
            if j in q.first and mark in q.first and q.x[j]>q.x[mark]:
                if p.raw=='C' or t==p.day-1:
                    return j in q.y and mark in q.y and q.y[j]>q.y[mark]
        return False
    if mark=='stop' or not d['fresh'][p.day-1,j] or np.round(d['c'][p.day-1,j],12)<=mark:
        return False
    p.allowed.append(j)
    return p.raw!='B' or len(p.allowed)==1
