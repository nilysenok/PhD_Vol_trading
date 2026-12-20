import numpy as np
from daily3 import take
from daily3 import frame
from rules190 import decide as decide190
LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key=='D':
        return decide190(d,p,key,s,old,held,fills,trace)
    on=d['hour_k'][i-1,8]
    if p.meeting:
        s.clear()
        leaving = old&p.prev&~p.base&h&on
        added=np.flatnonzero(p.base&~p.prev&~h)
        s['pool']=set(np.flatnonzero(leaving))
        s['pair']=dict(zip(sorted(s['pool']),added))
        s['since']=i
        trace[leaving]=1
        return p.base
    if 'since' not in s:
        return None
    if 'given' in s:
        j,u=s['given']
        if not on[j] or (u is not None and on[u]):
            s.clear()
            return p.base
        return None
    t=s['since']
    close=d['hour_c'][:i,8].round(12)
    winners=[]
    for j in sorted(s['pool']):
        if not (fills[9*t:,j]<0).any():
            continue
        score=key=='E'
        if key=='A':
            z=close[t-1:i-1,j]
            score=np.isfinite(z).any() and close[i-1,j]>np.nanmax(z)
        elif key=='B':
            earlier=frame(d,i-1)
            score=earlier.valid[j] and j not in earlier.first[:3] and j in p.first[:3]
        elif key in 'CF' and j in s['pair']:
            u=s['pair'][j]
            if (fills[9*t:,u]>0).any():
                a,b,c=np.round(close[[t-1,i-2,i-1],j]/close[[t-1,i-2,i-1],u],12)
                score=key=='F' or b<=a<c
        if score:
            trace[j]=2
            s['pool'].remove(j)
            if on[j]:
                winners.append(j)
    if winners and h.sum()<3:
        free=np.flatnonzero(p.base&~on&~h)
        if p.base.sum()<3 or len(free):
            team=p.base.copy()
            u=None
            if team.sum()==3:
                u=free[-1]
                team[u]=False
            j=winners[0]
            team[j]=True
            trace[j]=3
            s['given']=j,u
            return team
    return None
