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
        if 'a' in s:
            j = s['a']
            trace[j] = 4 if p.base[j] else 5
        s.clear()
        return p.base
    if 'done' in s:
        return
    u = take(p)
    q = frame(d,i-1)
    if 'a' in s:
        a,b = s['a'],s['b']
        stop = False
        if key in 'AG':
            stop = p.valid[a] and not u[a]
        if key in 'BI' and d['fresh'][i-1,a]:
            price = d['c'][i-1,a]
            stop = s['above'] and price<=s['price']
            s['above'] |= price>s['price']
        if key in 'CJ':
            hit = p.valid[a] and p.valid[b] and p.x[b]>p.x[a]
            stop = hit and s['high']
            s['high'] = hit
        if stop:
            trace[a] = 3
            s['done'] = True
            return p.base
        return
    special = key in 'CFJ'
    remove = old&~u&p.valid
    if special:
        remove &= p.active&~h
    choices = p.first[remove[p.first]]
    if (special or old.sum()==3) and not len(choices):
        return
    b = choices[-1] if special or old.sum()==3 else None
    ok = u&~old&~h&q.valid
    if key in 'AD':
        ok &= (p.x==1)&(q.x<1)
    elif key in 'BE':
        ok &= np.isin(np.arange(len(h)),q.first[:3])&~q.passed
    elif key in 'CF':
        ok &= q.full&q.full[b]&p.full&p.full[b]
        ok &= (q.x<q.x[b])&(q.y<q.y[b])&(p.x>p.x[b])&(p.y>p.y[b])
    else:
        ok &= ~take(q)
    pool = p.first[ok[p.first]]
    if len(pool):
        a = pool[0]
        s.update(a=a,b=b,high=False,above=False,price=d['c'][i-1,a])
        v = old.copy()
        if b is not None:
            v[b],trace[b] = False,2
        v[a],trace[a] = True,1
        return v
