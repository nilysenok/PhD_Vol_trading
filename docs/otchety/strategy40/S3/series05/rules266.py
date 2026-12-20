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
        return p.base
    if key=='D':
        return
    if not h.any() and (fills[-9:]<0).any():
        s.clear()
        trace[(fills[-9:]<0).any(0)] = 1
        if key=='F':
            return take(p)
        r = np.zeros_like(old)
        if key in 'AG':
            s['start'] = i
        elif p.base.any():
            order = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
            j = order[p.base[order]][0]
            s.update(j=j,start=i)
            r[j],trace[j] = True,2
        return r
    if not s or key=='E':
        return
    t = s['start']
    if key in 'AG':
        path = d['hour_k'][t-1:i].reshape(-1,len(old))[8:]
        eligible = p.valid&p.passed&p.base&p.active&~path.all(0)
        if key=='A':
            eligible &= d['fresh'][t-1]&(d['c'][i-1]>d['c'][t-1])
        pool = np.flatnonzero(eligible)
        if len(pool):
            j = pool[np.argmax(np.argmax(~path[::-1,pool],axis=0))]
            r = np.zeros_like(old)
            r[j],trace[j] = True,2
            s.clear()
            return r
        return
    j = s['j']
    buys = np.flatnonzero(fills[t*9:,j]>0)+t*9
    if key in 'CJ':
        if len(buys):
            s.clear()
        elif not h.any() and p.valid[j] and not take(p)[j]:
            r = np.zeros_like(old)
            names = take(p)
            if key=='J':
                names &= p.base
            pool = p.first[names[p.first]]
            trace[j] = 6
            if len(pool):
                r[pool[0]],trace[pool[0]] = True,5
            s.clear()
            return r
        return
    if not len(buys):
        return
    if not s.get('ok'):
        buy = buys[-1]
        if buy//9==i-1:
            price = d['hour_o'][i-1,buy%9,j]
        else:
            price = d['c'][i-2,j] if d['fresh'][i-2,j] else np.inf
        if key=='B' and not (h[j] and d['fresh'][i-1,j] and d['c'][i-1,j]>price):
            return
        s['ok'] = True
        trace[j] = 3
        if key=='B':
            return
    q = frame(d,i-1)
    cross = p.valid&q.valid&p.valid[j]&q.valid[j]&(q.x<=q.x[j])&(p.x>p.x[j])
    add = cross&p.base&~old
    if add.any():
        trace[add] = 4
        return add|old
