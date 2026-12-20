import numpy as np
from daily3 import frame,take,empty


def schedule(d):
    r,e = empty(d,'ABCHD')
    prev = None
    ids = np.arange(d['hh'].shape[1])
    for i in np.flatnonzero(d['row']):
        p = frame(d,i)
        j = p.lead
        for key in r:
            r[key][i] = r[key][i-1]
        if not d['row'][i-1]:
            for key in r:
                r[key][i] = take(p)
                e[key][i] = True
        elif j is not None and j!=prev:
            r['H'][i] = take(p)
            r['A'][i] = take(p,ids!=j)
            r['D'][i] = take(p,ids!=p.first[2]) if len(p.first)>2 else take(p)
            ranks = np.r_[p.first,ids[~p.valid]]
            old = ranks[(ranks!=j)&r['B'][i-1,ranks]]
            r['B'][i] = np.isin(ids,old[:2])
            r['B'][i,j] = p.passed[j]
            for k in 'ABDH':
                e[k][i] = True
            if r['C'][i-1,j]:
                on = p.first[p.first!=j][:2]
                r['C'][i] = np.isin(ids,on)&p.passed
                r['C'][i,j] = True
                e['C'][i] = True
        if j is not None:
            prev = j
    return r,e
