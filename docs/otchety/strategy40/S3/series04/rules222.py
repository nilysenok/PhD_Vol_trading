import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key!='E':
        stage = s.setdefault('stage',np.zeros(17,int))
        day = s.setdefault('when',np.zeros(17,int))
        stage[(fills[-9:]!=0).any(0)] = 0
        op = d['hour_o'].reshape(-1,17)
        price = d['c'][i-1].round(12)
        live = h&p.base&old&d['hour_k'][i-1,8]
        for j in np.flatnonzero(live&(stage<2)):
            t = np.flatnonzero(fills[:,j]>0)[-1]
            entry = np.round(op[t,j],12)
            valid = d['fresh'][i-1,j]
            if stage[j]==0:
                if valid and price[j]<entry:
                    stage[j],day[j] = 1,i
                    trace[j] = 1
                continue
            if key=='D':
                continue
            u = day[j]*9+d['lag'][1]-1
            if not np.isfinite(op[u,j]):
                stage[j] = 2
                continue
            if key=='A':
                yes = valid and price[j]>=np.round(op[u,j],12)
            elif key=='B':
                idx = np.arange(t//9,i-1)
                past = d['c'][idx[d['fresh'][idx,j]],j].round(12)
                yes = valid and price[j]>entry and np.all(past<price[j])
            elif key=='C':
                other = held[u-1].astype(bool)
                other[j] = False
                yes = np.any(fills[u:,other]<0)
            else:
                yes = True
            if yes:
                trace[j] = 2
                stage[j] = 2
    return p.base if p.meeting else None


def size(g,x,key,lag):
    from firstSize4 import schedule
    return schedule(g,x,key,lag,np.zeros_like(x['held']))
