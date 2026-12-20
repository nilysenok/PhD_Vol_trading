from roles3 import drive,select
from component3 import parts
import numpy as np


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in ('A','B','C','D','E','lift')}
    def step(p,s):
        values,heads = parts(p,d)
        now = heads[:2]
        was = s.get('leaders',(None,None))
        age = s.get('age',[0,0])
        s['leaders'] = now
        s['age'] = [0 if j is None else age[k]+1 if was[k]==j else 1 for k,j in enumerate(now)]
        out = {}
        if p.init:
            out = dict.fromkeys('ABCDEF',p.target)
        if None in now or None in was:
            s['lock'] = None
            return out
        change = [a!=b for a,b in zip(was,now)]
        def assign(k,j=None):
            if j is None or not p.previous[k][j]:
                out[k] = p.target
            else:
                stats[k][p.day,j] = 1
                out[k] = select(p,np.arange(len(p.x))==j)
        for t,(a,b) in enumerate((('A','B'),('D','E'))):
            if change[t]:
                if not change[1-t]:
                    assign(a,was[1-t])
                j = was[t]
                guard = values[t,j]<0 and values[2,j]>=0
                assign(b,j if guard else None)
        if all(change):
            out['F'] = p.target
        if any(change):
            senior = int(age[1]>age[0])
            if s['lock'] is not None:
                j,waiting = s['lock']
                if change[waiting]:
                    stats['lift'][p.day,j] = 1
                    s['lock'] = None
            elif was[0]!=was[1] and change[senior] and not all(change):
                j = was[senior]
                if p.previous['C'][j]:
                    s['lock'] = j,1-senior
            assign('C',None if s['lock'] is None else s['lock'][0])
        return out
    r,m = drive(d,'ABCDEF',step)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]
