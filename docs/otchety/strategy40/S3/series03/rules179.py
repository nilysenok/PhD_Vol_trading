import numpy as np
from roles3 import drive


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def action(p,s):
        i = p.day
        out = {}
        if not p.meeting:
            return out
        ids = p.first[:3]
        seen = s.setdefault('met',np.zeros((17,17),bool))
        old = s.get('last')
        s['last'] = p.lead
        if p.init:
            seen[np.ix_(ids,ids)] = True
            return dict.fromkeys(stats,p.target)
        out['D'] = p.target
        if old is None or not (p.previous['H'][old] and p.previous['H'][p.lead]):
            out['A'] = p.target
        elif not np.array_equal(p.previous['A'],p.target):
            stats['A'][i,p.lead] = 1
        for k in 'BE':
            a = out[k] = p.target.copy()
            for j in p.pace:
                if j in ids or not (p.previous[k][j] and p.active[j] and p.passed[j]):
                    continue
                eligible = p.y[ids]<p.y[j]
                if k=='B':
                    eligible &= ~seen[j,ids]
                if eligible.any():
                    stats[k][i,ids[eligible][0]] = 1
                    if a.sum()==3:
                        a[ids[-1]] = False
                    a[j] = True
                    break
        seen[np.ix_(ids,ids)] = True
        live = d['k'][:i]&d['fresh'][:i]
        starts = {}
        for j in np.flatnonzero(live[-1]):
            prior = np.flatnonzero(~live[:,j])
            if len(prior) and d['fresh'][prior[-1],j]:
                starts[j] = prior[-1]+1
        for k in 'CF':
            r = p.previous[k]
            prev = r&p.valid&p.passed
            if np.rint(p.x[p.target].sum()*1e12)<=np.rint(p.x[prev].sum()*1e12):
                continue
            dated = {a for j,a in starts.items() if p.target[j]}-{a for j,a in starts.items() if r[j]}
            if (len(dated)>=2 if k=='C' else (p.target&p.active).sum()>=2):
                out[k] = p.target
                stats[k][i,p.target&~r] = 1
        return out
    r,m = drive(d,'ABCDEF',action)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]
