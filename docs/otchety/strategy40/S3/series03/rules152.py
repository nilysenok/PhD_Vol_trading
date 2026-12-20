import numpy as np
from daily3 import frame,take,empty


def schedule(d):
    r,m = empty(d,'ABCHDE')
    old = last = prev = before = None
    won = set()
    for i in np.flatnonzero(d['row']):
        p = frame(d,i)
        now = (p.price[0],p.pace[0]) if len(p.price) else None
        new = set('ABCHDE') if not d['row'][i-1] else set()
        if now:
            a,b = now
            if a!=last:
                new.add('D')
            if a==b:
                if a!=old:
                    new.add('H')
                    if prev and prev[1]==old:
                        new.add('A')
                if prev and before and prev[0]!=before[0] and prev[1]!=before[1] and a not in prev:
                    new.add('C')
                won.add(a)
                old = a
            elif prev==(b,a) and a in won:
                new.add('B')
            last = a
        target = take(p)
        for k in r:
            if k=='E' and d['row'][i-1]:
                r[k][i] = r['D'][i-1]
                m[k][i] = m['D'][i-1] and d['row'][i-2]
            else:
                r[k][i] = target if k in new else r[k][i-1]
                m[k][i] = k in new
        before,prev = prev,now
    return r,m
