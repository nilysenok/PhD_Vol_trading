"""Known transitions include an open episode only through its last observed day."""
import numpy as np
from math import fsum


def paths(d,j):
    t = np.flatnonzero(d['fresh'][:,j])
    k = d['k'][t,j]
    c = d['c'][t,j]
    moves = np.r_[0,np.log(c[1:]/c[:-1])+d['paid'][t[1:],j]]
    start = np.flatnonzero(k[1:]&~k[:-1])+1
    end = np.flatnonzero(~k[1:]&k[:-1])+1
    for a in start[d['row'][t[start]]]:
        past = end[end>a]
        stop = past[0] if len(past) else len(t)-1
        yield moves[a+1:stop+1],bool(len(past))


def score(d):
    result = {k:np.full(17,np.nan) for k in 'ABCHGJ'}
    for j in np.flatnonzero(d['fresh'][-1]):
        history = list(paths(d,j))
        depth = min(5,len(history[-1][0])) if history and not history[-1][1] else 0
        for seq,records in [('ABC',history),('HGJ',[(q,v) for q,v in history if v])]:
            cost,steps,risks,alive = 0,[],{},[]
            for p,done in records:
                if len(p):
                    cost += 1
                steps.extend(p)
                for age in range(len(p)):
                    risks.setdefault(age,[]).append(int(age+1<len(p) or not done))
                if depth and len(p)-int(done)>=depth:
                    alive.append(fsum(p[:depth])-.001)
            if len(steps)>=3:
                result[seq[0]][j] = (fsum(steps)-.001*cost)/len(steps)
                result[seq[1]][j] = fsum(sum(r)/len(r) for r in risks.values())/len(risks)
            if len(alive)>=2:
                result[seq[2]][j] = np.quantile(alive,.25)
    return result
