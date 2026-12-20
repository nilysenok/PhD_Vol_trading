import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        s.clear()
        if p.base.sum()==3:
            s['ranks'] = p.first[p.base[p.first]]
        return p.base
    u = take(p)
    if key=='D':
        return u
    if 'ranks' not in s:
        return
    a,b,c = s['ranks']
    sale = (fills[-9:,a]<0).any() and not h[a]
    if key in 'AEG':
        if not (sale if key!='G' else not d['hour_k'][i-1,8,a]):
            return
        trace[a] = 1
        s.clear()
        if key!='E':
            u[a] = False
        return u
    if key in 'CJ':
        from daily3 import frame
        q = frame(d,i-1)
        if not (h[a] and q.valid[a] and p.valid[a]):
            return
        for j in (b,c):
            if not (p.valid[j] and q.valid[j]):
                continue
            if (q.x[j],-j)>=(q.x[a],-a) or (p.x[j],-j)<=(p.x[a],-a):
                continue
            if key=='C' and (p.x[j],-j)<=(q.x[a],-a):
                continue
            trace[j] = 4
            team = np.zeros_like(old)
            u[a] = False
            team[p.first[u[p.first]][:2]] = True
            team[a] = True
            s.clear()
            return team
        return
    if 'other' in s:
        j = s['other']
        if key=='F' or (fills[-9:,j]>0).any():
            trace[j] = 3
            s.clear()
            return u
        return
    if sale and 'open' not in s:
        s['open'] = True
        trace[a] = 1
    if 'open' in s:
        team = old.copy()
        team[a] = False
        choices = p.first[(u&~p.base&~h)[p.first]]
        if len(choices):
            j = choices[0]
            s['other'] = j
            trace[j],team[j] = 2,True
            if key=='I' and not u[c]:
                team[c] = False
        if (team!=old).any():
            return team
