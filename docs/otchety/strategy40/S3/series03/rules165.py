import numpy as np
from roles3 import drive


def collect(d):
    op,cl = d['hour_o'],d['hour_c']
    c,obs = d['c'],d['fresh']
    cnt = np.cumsum(obs,axis=0)
    scores = np.zeros((3,c.shape[1]),int)
    full = np.isfinite(op).all(1)&np.isfinite(cl).all(1)
    ends = np.isfinite(cl[:,0])&np.isfinite(cl[:,-1])&(cnt-obs>=125)
    counts = {k:np.zeros_like(c,int) for k in ('A','robust','B','C','noB','noC','banB','banC')}
    def better(z,y,j,a):
        return z>y or z==y and j<a
    def score(i,j,end):
        h = c[:i,j][obs[:i,j]][-125:]
        return np.round(end/np.maximum(end,h.max()),12)
    def clean(t,j,first,adjust):
        v = c[:t+1,j][obs[:t+1,j]].copy()
        if adjust:
            v[-(t+1-first):] /= np.cumprod(cl[first:t+1,0,j]/op[first:t+1,0,j])
        return np.round(v[-1]/v[-126:].max(),12)
    def step(p,state):
        if not p.meeting:
            return {}
        i,t = p.day,p.day-1
        out = {k:p.target.copy() for k in 'ABCDEF'}
        if not p.init:
            start = state['start']
            for idx,key in enumerate('AD'):
                ratio = np.round(scores[idx]/np.maximum(scores[2],1),12)
                order = p.first[np.argsort(-ratio[p.first],kind='stable')]
                out[key] = p.passed&np.isin(np.arange(len(p.x)),order[:3])
            for k in 'BCEF':
                rights = p.previous[k]
                for a,j in zip(np.flatnonzero(rights&~p.target),np.flatnonzero(p.target&~rights)):
                    if k in 'BE':
                        ds = np.flatnonzero(ends[:i,a]&ends[:i,j])
                        if not len(ds):
                            if k=='B':
                                counts['noB'][i,a] = 1
                            continue
                        u = ds[-1]
                        hours = [0,-1] if k=='B' else [-1]
                        ok = all(better(score(u,j,cl[u,h,j]),score(u,a,cl[u,h,a]),j,a)
                                 for h in hours)
                    else:
                        good = obs[start:i]&np.isfinite(op[start:i,0])&np.isfinite(cl[start:i,0])
                        if not good[:,[a,j]].all() or min(cnt[t,a],cnt[t,j])<126:
                            if k=='C':
                                counts['noC'][i,a] = 1
                            continue
                        ok = better(clean(t,j,start,k=='C'),clean(t,a,start,k=='C'),j,a)
                    if k in 'BC':
                        counts[k][i,a] = 1
                        counts['ban'+k][i,a] = int(not ok)
                    if not ok:
                        out[k][j] = False
                        out[k][a] = True
        eligible = p.valid&full[t]&(cnt[t]>=126)
        scores[2] += eligible
        scores[1] += eligible&p.target
        counts['A'][i] = eligible
        for j in np.flatnonzero(eligible&p.target):
            what = score(t,j,c[t,j]/(cl[t,:,j]/op[t,:,j])).min()
            ahead = sum(better(p.x[a],what,a,j) for a in p.first if a!=j)
            if ahead<3:
                scores[0,j] += 1
                counts['robust'][i,j] = 1
        state['start'] = i
        return out
    r,m = drive(d,'ABCDEF',step)
    return r,m,counts


def schedule(d):
    return collect(d)[:2]
