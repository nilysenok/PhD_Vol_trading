import numpy as np
from roles3 import drive


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def action(p,s):
        i = p.day
        out = {}
        if p.init:
            return dict.fromkeys(stats,p.target)
        prior = d['c'][i-2].round(12)
        close = p.close.round(12)
        group = np.flatnonzero(p.previous['H'])
        good = p.fresh&d['fresh'][i-2]
        if len(group)==3 and good[group].all():
            down = group[close[group]<prior[group]]
        else:
            down = np.array([],int)
        for k in 'AD':
            if k in s:
                watch,prices = s[k]
                if p.fresh[watch].all():
                    wins = watch[close[watch]>=prices]
                    if len(wins):
                        del s[k]
                        ok = len(wins)==1 and p.active[wins[0]]
                        stats[k][i,wins[0]] = 1 if ok else 2
                        if ok:
                            out[k] = p.target
            elif len(down)==3 or (k=='D' and len(down)):
                s[k] = down,prior[down]
        current = None
        if len(down)==2:
            j = np.setdiff1d(group,down)[0]
            if p.active[j]:
                current = j
        if 'B' in s:
            j,watch,prices = s['B']
            if not (p.active[j] and p.fresh[j]) or (p.fresh[watch].all() and (close[watch]>=prices).all()):
                del s['B']
        elif current is not None:
            s['B'] = current,down,prior[down]
        if len(down)==3:
            ratio = d['c'][i-1]/d['c'][i-2]
            base = np.exp(np.log(ratio[group]).mean())
            pool = good&~p.previous['H']&((ratio/base).round(12)<1)
            s['C'] = group,d['c'][i-2],pool
        if not p.meeting:
            return out
        for k,j in [('B',s.get('B',(None,))[0]),('E',current)]:
            result = p.target.copy()
            if j is not None and p.previous[k][j] and p.passed[j] and p.valid[j] and not result[j]:
                if result.sum()==3:
                    result[p.first[result[p.first]][-1]] = False
                result[j] = True
                stats[k][i,j] = 1
            out[k] = result
        out['C'] = p.target.copy()
        out['F'] = p.target
        if 'C' in s:
            ids,before,candidates = s.pop('C')
            rel = p.close/before
            mean = np.exp(np.log(rel[ids]).mean())
            for j in np.flatnonzero(candidates&p.target&~p.previous['C']):
                yes = p.fresh[ids].all() and round(float(rel[j]/mean),12)>=1
                stats['C'][i,j] = 1 if yes else 2
                out['C'][j] = yes
        return out
    r,m = drive(d,'ABCDEF',action)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]
