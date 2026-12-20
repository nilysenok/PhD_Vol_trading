import numpy as np


def schedule(d):
    x = d['hh'].round(12)
    c = d['c']
    picks = {k:np.zeros_like(x,bool) for k in 'ABCHPGQ'}
    event = {k:np.zeros(len(x),bool) for k in picks}
    recent = None
    for i in np.flatnonzero(d['row']):
        t = i-1
        good = np.isfinite(x[t])&(x[t]>0)&d['fresh'][t]
        pool = np.flatnonzero(good)
        rank = pool[np.argsort(-x[t,pool],kind='stable')]
        full = d['fresh'][i-6:i].all(0)&good
        rising = (c[t-5]<np.min(c[t-4:t+1],axis=0))&full&d['k'][t]&d['passed'][t]
        lead = np.flatnonzero(full)
        change = False
        if len(lead):
            returns = c[t,lead]/c[t-5,lead]
            top = lead[np.argmax(x[t,lead])]
            best = lead[np.argmax((returns/np.median(returns)).round(12))]
            if top==best and top!=recent:
                recent,change = top,True
        week = d['week'][t]!=d['week'][i]
        month = d['month'][t]!=d['month'][i]
        checks = dict(A=(rising&~picks['A'][t]).any(),
                      B=(picks['B'][t]&~d['k'][t]&d['k'][t-1]).any(),C=change,
                      P=month,Q=month,H=week,G=week)
        for k,r in picks.items():
            r[i] = r[t]
            if not d['row'][t] or checks[k]:
                event[k][i] = True
                keep = r[t]&d['k'][t]&(k in 'AHP')
                add = rank[~keep[rank]][:3-keep.sum()]
                r[i] = keep
                r[i,add] = d['passed'][t,add]
    return picks,event
