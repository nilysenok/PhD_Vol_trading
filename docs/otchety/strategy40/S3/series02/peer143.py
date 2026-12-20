import numpy as np


def score(d):
    def places(t):
        xs = np.round(d['hh'][t],12)
        return list(np.argsort(-np.where(d['fresh'][t]&(xs>0)&np.isfinite(xs),xs,-np.inf),
                               kind='stable')[:sum(d['fresh'][t]&(xs>0)&np.isfinite(xs))])
    row = places(-1)
    heads = row[:2]
    def age(j):
        if not d['k'][-1,j]:
            return None
        off = np.where(~d['k'][:,j])[0]
        return len(d['k'])-1-off[-1] if len(off) else None
    def mark(extra=None):
        slots = heads+([] if extra is None else [extra])
        return [float(j in slots) if j in row else np.nan for j in range(17)]
    a = None
    for j in row[2:]:
        if all(age(i) and age(j) and abs(age(i)-age(j))>=6 for i in heads):
            a = j
            break
    b = row[2] if len(row)>2 else None
    c,f = d['c'],d['fresh']
    if b is not None and d['previous']:
        t = len(c)-1
        while d['month'][t-1]==d['month'][-1]:
            t -= 1
        prev = places(t-1)[:2]
        if len(prev)==2 and all(i not in heads for i in prev):
            for j in row[2:]:
                if d['previous']['B'][j] and j not in prev:
                    if f[t,b] and f[t,j] and c[-1,b]*c[t,j]>c[t,b]*c[-1,j]:
                        break
                    b = j
                    break
    weak = all(f[-6,i] and c[-6,i]>c[-1,i] for i in heads)
    win = [j for j in row[2:] if not weak or f[-6,j] and c[-6,j]<c[-1,j]]
    return dict(A=mark(a),B=mark(b),C=mark(win[0] if win else None),H=mark())
