from roles3 import drive
import numpy as np


def accept(d,p,last,key,a,j,w):
    i = p.day
    if key in 'AD':
        y = d['hh'][i-2].round(12)
        cross = d['fresh'][i-2]&(y>0)&(y<=y[a])&(p.x>p.x[a])
        return (d['fresh'][i-2,a] and y[a]>0 and cross[j] and
                (key=='D' or (cross&w).any()))
    if key in 'BE':
        y = d['hh'][last:i-1].round(12)
        active = (y>0)&np.isfinite(y)&d['fresh'][last:i-1]
        q = w&active&active[:,[a]]&(y>y[:,[a]])
        at,candidate = np.where(q)
        if p.x[j]<=p.x[a] or not len(at):
            return False
        t = candidate[0]
        return key=='E' or (p.passed[t] and p.x[t]>p.x[a])
    if not d['fresh'][last-1,[a,j]].all():
        return False
    valid = d['fresh'][last:i]&d['fresh'][last-1:i-1]
    starts = valid&d['k'][last:i]&~d['k'][last-1:i-1]
    _,names = np.where(starts&w&d['fresh'][last-1])
    if not len(names):
        return False
    idx = [j,names[0],a]
    x,b,y = (p.close[idx]/d['c'][last-1,idx]).round(12)
    return x>y if key=='F' else x>b>y


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def choose(p,s):
        if not p.meeting:
            return {}
        out = {}
        for k in stats:
            old = p.previous[k]
            new = p.target.copy()
            w = p.valid&~(old|p.target)
            for a,j in zip(np.flatnonzero(old&~p.target),np.flatnonzero(p.target&~old)):
                if not (p.active[a] and p.passed[a] and p.valid[a]):
                    continue
                ok = accept(d,p,s['last'],k,a,j,w)
                stats[k][p.day,j] = 1 if ok else 2
                if not ok:
                    new[a],new[j] = True,False
            out[k] = new
        s['last'] = p.day
        return out
    r,m = drive(d,'ABCDEF',choose)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]
