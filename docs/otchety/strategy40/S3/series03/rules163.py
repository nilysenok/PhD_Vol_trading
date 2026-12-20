import numpy as np
from roles3 import drive


def collect(d):
    x = d['c']
    obs = d['fresh']
    opens = d['hour_o'][:,0,:]
    labels = 'ABCDE'
    draws = {k:np.zeros_like(x,int) for k in ('B','C','banB','banC')}
    beginning = {k:np.full(x.shape[1],-1) for k in labels}
    costs = np.full(x.shape[1],np.nan)
    records = np.zeros_like(obs)
    def step(p,state):
        if not p.meeting:
            return {}
        t = p.day-1
        out = {}
        for k in labels:
            prior = p.previous[k]
            chosen = p.target.copy()
            for a,b in zip(np.flatnonzero(prior&~chosen),np.flatnonzero(chosen&~prior)):
                u = beginning[k][a]
                assert u>=0
                block = False
                if k=='C':
                    days = np.flatnonzero(records[:p.day,a])
                    days = days[obs[days-1,a]&obs[days-1,b]&np.isfinite(opens[days,a])&
                                np.isfinite(opens[days,b])]
                    if len(days):
                        gaps = np.log(opens[days,a]/x[days-1,a])-np.log(x[days-1,b]/opens[days,b])
                        draws[k][p.day,a] = len(gaps)
                        block = np.round(np.median(gaps),12)<0
                elif obs[t,b] and obs[u,b]:
                    y = np.log(x[t,b]/x[u,b])
                    level = 0.001 if k=='E' else 0.
                    if k=='A':
                        if not obs[t,a]:
                            continue
                        hist = x[u:t+1,a][obs[u:t+1,a]]
                        level = np.log(hist.max()/x[t,a])
                    if k=='B':
                        if not np.isfinite(costs[a]):
                            continue
                        level = costs[a]
                        draws[k][p.day,a] = 1
                    block = round(float(y),12)<=round(float(level),12)
                if block:
                    chosen[a],chosen[b] = True,False
                    if k in 'BC':
                        draws['ban'+k][p.day,a] = 1
            if k=='B':
                for a in np.flatnonzero(prior&~chosen):
                    u = beginning[k][a]
                    costs[a] = max(0.,np.log(x[u,a]/x[t,a])) if obs[t,a] and obs[u,a] else np.nan
            beginning[k][~prior&chosen] = t
            out[k] = chosen
        records[p.day] = p.target&~p.previous['H']
        return out
    r,m = drive(d,labels,step)
    return r,m,draws


def schedule(d):
    return collect(d)[:2]
