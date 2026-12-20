import numpy as np
from daily3 import take
from daily3 import frame

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    v = old.copy()
    u = take(p)
    q = frame(d,i-1)
    if key in 'BEI':
        if 'base' not in s:
            s['base'] = old.copy()
        if d['month'][i]!=d['month'][i-1]:
            v = u.copy()
            if 'extra' in s:
                j = s['extra']
                if h[j] and v[j]:
                    trace[j] = 5
                else:
                    trace[j] = 6
                    if key!='E':
                        v[j] = False
            s.clear()
            s['base'] = u
            return v
        if 'extra' in s:
            a = s['extra']
            history = fills[s['start']*9:,a]
            buy = np.flatnonzero(history>0)
            if len(buy) and (history[buy[0]+1:]<0).any():
                s.pop('extra')
                v[a],trace[a] = False,4
                return v
            return
        if 'start' in s or s['base'].sum()==3:
            return
        ok = p.passed&p.active&p.valid&~s['base']
        if key=='I':
            pool = p.first[ok[p.first]]
        else:
            path = d['hour_k'][i-2:i].reshape(-1,len(h))[-10:]
            pool = np.flatnonzero(ok&~path.all(0))
            age = np.argmax(~path[::-1,pool],axis=0)
            pool = pool[np.argsort(-age,kind='stable')]
        if len(pool):
            a = pool[0]
            v[a],trace[a] = True,1
            s.update(extra=a,start=i)
            return v
        return
    if key in 'CFJ':
        leave = old&p.valid&~np.isin(np.arange(len(h)),p.first[:3])&~p.passed
        if key=='F':
            leave = old&p.valid&~u
        v[leave],trace[leave] = False,2
        ok = u&~v
        if key!='J':
            ok &= q.valid&~take(q)
        pool = p.first[ok[p.first]]
        if v.sum()<3 and len(pool):
            v[pool[0]],trace[pool[0]] = True,1
        if not np.array_equal(old,v):
            return v
        return
    if 'pair' in s:
        a,b = s['pair']
        history = fills[s['start']*9:,a]
        buy = np.flatnonzero(history>0)
        if len(buy) and (history[buy[0]+1:]<0).any():
            trace[a] = 4
            s.clear()
        elif (p.valid[a] and p.valid[b] and q.valid[a] and q.valid[b] and
              p.passed[b] and p.active[b] and q.x[b]<q.x[a] and p.x[b]>p.x[a]):
            v[a],v[b] = False,True
            trace[a],trace[b] = 2,3
            s.clear()
            return v
        return
    entrants = p.first[(u&~old)[p.first]]
    add = entrants[:3-old.sum()]
    if len(add):
        v[add],trace[add] = True,1
        return v
    for a in entrants:
        for b in p.first[(old&~u)[p.first]][::-1]:
            if p.x[a]>p.x[b] and (key=='G' or q.valid[a] and q.valid[b] and q.x[a]<q.x[b]):
                v[a],v[b] = True,False
                trace[a],trace[b] = 1,2
                if key!='D':
                    s.update(pair=(a,b),start=i)
                return v
