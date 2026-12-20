import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        s.clear()
        return p.base
    if 'done' in s:
        return
    o,c = d['hour_o'][i-1],d['hour_c'][i-1]
    full = np.isfinite(o+c).all(0)
    path = d['hour_k'][i-2:i].reshape(-1,len(old))[-10:]
    up = path[-1]&~path.all(0)
    pool = np.flatnonzero(up&full&p.valid&p.passed&~old)
    times = {j:np.flatnonzero(~path[:,j])[-1] for j in pool}
    names = sorted(pool,key=times.get)
    def give(new,code,keep=None):
        mask = np.isin(np.arange(len(old)),new)
        trace[mask] = code
        if keep is not None:
            mask[keep] = True
        order = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
        add = order[(old&~mask)[order]][:3-mask.sum()]
        mask[add] = True
        s['done'] = True
        return mask
    if key=='F' and 'defer' in s:
        return give([j for j in s['defer'] if path[:,j].all()],3)
    if key in 'BI' and 'first' in s:
        for j in names:
            if key=='I' or not np.array_equal(s['pattern'],np.sign(c[:,j]-o[:,j])):
                return give([j],3,s['first'])
        return
    if len(names)<2:
        return
    a,b = names[:2]
    trace[names] = 1
    if key=='A':
        best,count = [a],10
        flat = d['hour_c'][:i].reshape(-1,len(old))
        for u,j in enumerate(names):
            end = 9*(i-1)+times[j]
            for k in names[u+1:]:
                w = flat[end-10:end,[j,k]]
                if len(w)!=10 or not np.isfinite(w).all():
                    continue
                overlap = (np.diff(w,axis=0)>0).all(1).sum()
                if overlap<count:
                    best,count = [j,k],overlap
        return give(best,2)
    if key in 'BI':
        team = give([a],2)
        s.clear()
        s.update(first=a,pattern=np.sign(c[:,a]-o[:,a]))
        return team
    if key in 'CJ':
        def low(j):
            hits = np.flatnonzero(c[:,j]==c[:,j].min())
            return hits[-1] if key=='C' else hits[0]
        x,y = low(a),low(b)
        return give([a,b] if max(x,y)<8 and x!=y else [a],2)
    if key=='F':
        s['defer'] = (a,b)
        return
    return give(names[:{'D':3,'E':1,'G':2}[key]],2)
