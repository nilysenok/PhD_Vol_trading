import numpy as np
from night3 import bars

LIVE = 'A'


def decide(d,p,key,state,old,held,fills,trace):
    if not p.meeting:
        return None
    target = p.base.copy()
    if p.init or key=='D':
        return target
    i = p.day
    if key=='A':
        y = p.x.copy()
        for j in np.flatnonzero(held[-1]&p.valid):
            bought = np.flatnonzero(fills[:,j]>0)[-1]
            amount = d['hour_div'][:i,:,j].reshape(-1)[bought+1:].sum()
            if amount>0:
                trace[j] = 1
                y[j] = min(1.,np.round(p.x[j]*(1.+amount/d['c'][i-1,j]),12))
        ids = np.flatnonzero(p.valid)
        order = ids[np.argsort(-y[ids],kind='stable')[:3]]
        return p.passed&np.isin(np.arange(len(y)),order)
    events = d['hour_div'][i-5:i].sum(1)>0
    if key in 'BE':
        gap,_ = bars(d,i,i-5)
        for a,b in zip(np.flatnonzero(old&~p.base),np.flatnonzero(p.base&~old)):
            paid = events[:,[a,b]].any(1)
            raw = gap[:,[a,b]]
            if not paid.any() or paid.all() or not np.isfinite(raw).all():
                continue
            x,y = np.round((raw[~paid] if key=='B' else raw).sum(0),12)
            trace[b] = 1 if y>x else 2
            if y<=x:
                target[a],target[b] = True,False
    else:
        for j in np.flatnonzero(target&~old):
            pos = np.flatnonzero(events[:,j])
            if not len(pos):
                continue
            t = i-5+pos[-1]
            if not d['fresh'][t-1:i,j].all():
                continue
            bar = np.flatnonzero(d['hour_div'][t,:,j]>0)[0]
            base = d['hour_o'][t,bar,j] if key=='C' else d['c'][t-1,j]
            high = np.max(d['c'][t:i-1,j],initial=base)
            target[j] = np.round(d['c'][i-1,j],12)>np.round(high,12)
            trace[j] = 1 if target[j] else 2
    return target
