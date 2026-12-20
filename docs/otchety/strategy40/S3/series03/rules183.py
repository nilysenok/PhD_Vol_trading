import numpy as np
from daily3 import take

LIVE = 'C'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    h = held[-1].astype(bool)
    if p.meeting:
        proposed = np.zeros(17,bool)
        proposed[p.pace[:3]] = True
        proposed &= p.passed
        prior = s.get('last',np.zeros(17,bool))
        since = s.get('start',9*i)
        s.clear()
        s.update(last=proposed,start=9*i)
        if prior.sum()!=3 or proposed.sum()!=3 or (prior&proposed).any():
            return proposed
        if key=='D':
            trace[proposed] = 1
            return proposed
        if key=='A':
            s['again'] = prior
            return proposed
        if key=='B':
            s['witness'] = p.lead
            return prior
        left,right = map(np.flatnonzero,(prior,proposed))
        if key=='E':
            s['steps'] = list(zip(left,right))
            old = prior
        else:
            wait = s['wait'] = {}
            for j,y in zip(left,right):
                if not p.active[j]:
                    continue
                if key=='C':
                    z = fills[since:,j]
                    buys = since+np.flatnonzero(z>0)
                    if not len(buys):
                        continue
                    sells = since+np.flatnonzero(z<0)
                    sells = sells[sells>buys[0]]
                    px = d['hour_o'].reshape(-1,17)[:,j]
                    net = np.log(px[sells]/px[buys[:len(sells)]])-.001
                    if not (net.round(10)>0).any():
                        continue
                trace[j] = 4
                wait[j] = y
    if 'again' in s:
        prior = s['again']
        group = prior|s['last']
        if p.full[group].all() and round(p.y[prior].sum()-p.y[s['last']].sum(),12)>0:
            del s['again']
            top = p.pace[group[p.pace]][:3]
            trace[top] = 2
            return np.isin(np.arange(17),top)&p.passed
    if 'witness' in s and len(p.price):
        if (p.price[0]==s['witness'])!=(p.pace[0]==s['witness']):
            del s['witness']
            trace[s['last']] = 3
            return s['last']
    if s.get('steps'):
        j,y = s['steps'].pop(0)
        out = old.copy()
        out[j],out[y] = False,True
        return out
    if 'wait' in s:
        out = s['last'].copy()
        for j,y in list(s['wait'].items()):
            if not p.active[j]:
                del s['wait'][j]
            else:
                out[j],out[y] = True,False
        if p.meeting or not np.array_equal(old,out):
            return out
