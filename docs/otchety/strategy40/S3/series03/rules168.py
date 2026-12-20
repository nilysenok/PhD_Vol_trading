import numpy as np
from roles3 import drive
from component3 import parts


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in ('A','B','C','try','drop')}
    marked = set()
    prior = dict.fromkeys('DEF')
    nan = np.full(d['hh'].shape[1],np.nan)
    def step(p,s):
        i = p.day
        (x,y,z),(g,u,t) = parts(p,d)
        out = {}
        same = g is not None and g==u
        if same and not s.get('same',False) and not p.init:
            out['A'] = p.target
            stats['A'][i,g] = 1
        s['same'] = same
        prev = s.get('x',nan)
        stopped = (x<=prev)&(prev>s.get('older',nan))
        levels = np.where(x<=prev,s.get('levels',nan),np.nan)
        levels[stopped] = s.get('y',nan)[stopped]
        trigger = y>levels
        if u is not None and trigger[u]:
            out['B'] = p.target
            stats['B'][i,u] = 1
        stats['drop'][i] = trigger
        if u is not None:
            stats['drop'][i,u] = 0
        levels[trigger] = np.nan
        s.update(older=prev,x=x,y=y,levels=levels)
        owner = s.get('owner')
        if t is not None and owner!=t:
            if t in marked:
                stats['try'][i,t] = 1
            if t not in marked or min(x[t],y[t])>min(x[owner],y[owner]):
                out['C'] = p.target
                s['owner'] = t
                if t in marked:
                    stats['C'][i,t] = 1
            marked.add(t)
        for k,j in zip('DEF',(t,g,u)):
            if j is not None and j!=prior[k]:
                out[k] = p.target
                prior[k] = j
        return dict.fromkeys('ABCDEF',p.target) if p.init else out
    r,m = drive(d,'ABCDEF',step)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]
