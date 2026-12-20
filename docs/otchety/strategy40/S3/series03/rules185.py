import numpy as np
from roles3 import drive


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def action(p,s):
        i = p.day
        out = {}
        if p.init:
            return dict.fromkeys(stats,p.target)
        c = d['c'][i-3:i].round(12)
        org = p.valid&p.passed&d['fresh'][i-3:i].all(0)&(c[1]<=c[0])&(c[2]>c[1])
        for k,r in [('A',1),('D',0)]:
            if org.sum()>=2+r and (org&p.active).sum()>r:
                stats[k][i,org] = 1
                out[k] = p.target
        if not p.meeting:
            return out
        pool = np.flatnonzero(p.full)
        move = np.full(17,np.nan)
        move[pool] = np.log(p.close[pool]/d['c'][i-6,pool]).round(12)
        for k in 'BE':
            use = pool
            if k=='B' and len(pool) and max(move[pool])>0:
                use = np.delete(pool,np.argmax(move[pool]))
            mean = np.round(move[use].mean(),12) if len(use) else np.nan
            basket = p.target.copy()
            prior = p.previous[k]
            for j,y in zip(np.flatnonzero(prior&~p.target),np.flatnonzero(p.target&~prior)):
                ok = move[y]>0 and move[j]<=mean<move[y]
                stats[k][i,y] = 1 if ok else 2
                if not ok:
                    basket[j],basket[y] = True,False
            out[k] = basket
        for k in 'CF':
            out[k] = p.target.copy()
            if len(p.first)>=3 and p.passed[p.first[2]]:
                j = p.first[2]
                voters = p.full.copy()
                voters[j] = False
                yes = voters&p.active&(p.y>=1)
                need = k=='C' and (yes&p.previous[k]).any()
                ok = yes.sum()*2>voters.sum()+int(need)
                stats[k][i,j] = 1 if ok else 2
                out[k][j] = ok
        return out
    r,m = drive(d,'ABCDEF',action)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]
