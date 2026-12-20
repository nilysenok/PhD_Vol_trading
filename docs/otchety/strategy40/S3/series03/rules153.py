import numpy as np
from daily3 import frame,take,empty


def leader(f,mask):
    p = f.price[mask[f.price]]
    q = f.pace[mask[f.pace]]
    return p[0] if len(p) and p[0]==q[0] else None


def schedule(d):
    r,m = empty(d,'ABCHDE')
    last = dict.fromkeys('ABDH')
    watch = None
    for i in np.flatnonzero(d['row']):
        p = frame(d,i)
        move = set('ABCHDE') if not d['row'][i-1] else set()
        j = watch
        if j is not None and d['fresh'][i-2:i,j].all() and p.passed[j] and p.active[j]:
            if not d['passed'][i-2,j] and not d['k'][i-2,j]:
                move.add('C')
                watch = None
        if p.lead is not None:
            v = p.lead
            watch = None if p.passed[v] or p.active[v] else v
        names = dict(A=leader(p,~r['A'][i-1]),D=leader(p,r['D'][i-1]),
                     B=leader(p,~p.active),H=p.lead)
        for k,v in names.items():
            if v is not None and v!=last[k]:
                last[k] = v
                move.add(k)
        if 'H' in move:
            move.add('E')
        for k in r:
            if k in move:
                subset = p.active if k in 'BE' and d['row'][i-1] else None
                r[k][i] = take(p,subset)
                m[k][i] = True
            else:
                r[k][i] = r[k][i-1]
    return r,m
