import numpy as np
from daily3 import frame,take,empty,delayed


def schedule(d):
    r,e = empty(d)
    prior = dict.fromkeys('ABH')
    split = False
    for i in np.flatnonzero(d['row']):
        p = frame(d,i)
        valid = p.pace[p.passed[p.pace]]
        a = p.price[0] if len(p.price) else None
        b = valid[0] if len(valid) else None
        c = p.lead is not None and prior['H'] is not None and prior['H']!=p.lead and split
        if p.lead is not None:
            split = False
        elif a is not None:
            split = True
        now = dict(A=a,B=b,H=p.lead)
        for key in r:
            changed = c if key=='C' else now[key] is not None and now[key]!=prior[key]
            if not d['row'][i-1] or changed:
                e[key][i] = True
                r[key][i] = take(p)
            else:
                r[key][i] = r[key][i-1]
        prior.update({k:v for k,v in now.items() if v is not None})
    return delayed(d,r,e)
