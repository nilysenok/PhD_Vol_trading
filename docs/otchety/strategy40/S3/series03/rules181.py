import numpy as np
from daily3 import take

LIVE = 'ABCEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key in 'AD':
        update = s.pop('next',None)
        if p.meeting:
            s['next'] = p.base
        if key=='D' or update is None:
            return update
        stable = held[-9:].all(0)&d['hour_k'][i-1].all(0)&~(fills[-9:]!=0).any(0)
        back = np.flatnonzero(stable&old&~update&take(p))
        if not len(back):
            return update
        new = update.copy()
        if new.sum()==3:
            pool = np.flatnonzero(new&~old)
            if not len(pool):
                return new
            rating = np.where(p.valid,p.x,-np.inf)
            new[pool[np.argsort(-rating[pool],kind='stable')[-1]]] = False
        new[back[0]] = True
        trace[back[0]] = 1
        return new
    if key in 'BE':
        if p.meeting:
            s['pending'] = (p.base&~old).any()
            return old&p.base
        if s.get('pending') and not (h&~p.base).any():
            confirmed = take(p)&p.base&~old
            if confirmed.any():
                s['pending'] = False
                ix = p.first[confirmed[p.first]]
                trace[ix[:1] if key=='B' else ix] = 2
                return old|(trace==2)
        return None
    if p.meeting:
        s.clear()
        removed = np.flatnonzero(old&h&~p.base)
        added = np.flatnonzero(~old&~h&p.base&p.active)
        if len(removed) and len(added):
            s['pair'] = removed[0],added[0],i*9
        return p.base
    if 'pair' not in s:
        return None
    j,y,t = s['pair']
    sold = np.flatnonzero(fills[t:,j]<0)
    bought = np.flatnonzero(fills[t:,y]>0)
    if not len(bought) or not len(sold):
        return None
    if (fills[t+bought[0]:,y]<0).any():
        s.clear()
        return None
    if not (p.active[j] and p.passed[j] and d['fresh'][i-1,[y,j]].all()):
        return None
    s.clear()
    op = d['hour_o'].reshape(-1,17)
    price = np.log(d['c'][i-1,y]/op[t+bought[0],y])-np.log(d['c'][i-1,j]/op[t+sold[0],j])-.001
    low = np.round(price,10)<0
    trace[j] = 3 if low else 4
    if low or key=='F':
        x = old.copy()
        x[y],x[j] = False,True
        return x
