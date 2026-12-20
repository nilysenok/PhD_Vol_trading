"""One-sided calendar and two independent price views. Day t is the last fully known day."""
import numpy as np
from types import SimpleNamespace


def frame(d,i):
    t = i-1
    x = d['hh'][t].round(12)
    valid = d['fresh'][t]&np.isfinite(x)&(x>0)
    full = valid&d['fresh'][i-6:i].all(0)
    pool = np.flatnonzero(full)
    y = np.full(len(x),np.nan)
    if len(pool):
        ratio = d['c'][t,pool]/d['c'][t-5,pool]
        y[pool] = (ratio/np.median(ratio)).round(12)
    def rank(mask,score):
        u = np.flatnonzero(mask)
        return u[np.argsort(-score[u],kind='stable')]
    first = rank(valid,x)
    price,pace = rank(full,x),rank(full,y)
    lead = price[0] if len(price) and price[0]==pace[0] else None
    return SimpleNamespace(x=x,y=y,valid=valid,full=full,first=first,price=price,pace=pace,
                           lead=lead,passed=d['passed'][t],active=d['k'][t])


def take(f,subset=None):
    ix = f.first if subset is None else f.first[subset[f.first]]
    return np.isin(np.arange(len(f.x)),ix[:3])&f.passed


def view(d,i):
    ix = d['hh'][i-1].round(12)
    valid = [j for j,x in enumerate(ix) if x>0 and np.isfinite(x) and d['fresh'][i-1,j]]
    raw = {j:d['c'][i-1,j]/d['c'][i-6,j] for j in valid if all(d['fresh'][i-6:i,j])}
    scale = np.median(list(raw.values())) if raw else 1.
    y = {j:np.round(v/scale,12) for j,v in raw.items()}
    first = sorted(valid,key=lambda j:-ix[j])
    price = [j for j in first if j in raw]
    pace = sorted(raw,key=lambda j:-y[j])
    lead = None if not raw or price[0]!=pace[0] else pace[0]
    return SimpleNamespace(x=ix,y=y,first=first,price=price,pace=pace,lead=lead,
        passed=set(np.flatnonzero(d['passed'][i-1])),active=set(np.flatnonzero(d['k'][i-1])))


def pick(f,subset=None):
    seq = [j for j in f.first if subset is None or j in subset]
    return set(seq[:3])&f.passed


def empty(d,labels='ABCH'):
    return ({k:np.zeros_like(d['fresh']) for k in labels},
            {k:np.zeros(len(d['row']),bool) for k in labels})


def delayed(d,rights,events):
    start = np.flatnonzero(d['row'])[0]
    for k,j in zip('ABC','DEF'):
        rights[j] = rights[k].copy()
        events[j] = events[k].copy()
        rights[j][start+1:] = rights[k][start:-1]
        events[j][start+1:] = events[k][start:-1]
        if start+1<len(d['row']):
            events[j][start+1] = False
    return rights,events


def assign(t,rights,marks,key,members,publish):
    if publish:
        rights[key][t,list(members)] = True
        marks[key][t] = True
    else:
        rights[key][t] = rights[key][t-1]
