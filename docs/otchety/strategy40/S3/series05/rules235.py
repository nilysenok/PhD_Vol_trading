import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    s[i-1] = old.copy()
    if p.meeting:
        return p.base
    from daily3 import frame
    q = frame(d,i-1)
    for j in p.first[:3]:
        if old[j] or not p.passed[j] or not d['hour_k'][i-1,8,j]:
            continue
        a = d['hour_k'][:i,:,j].ravel()
        steps = np.flatnonzero(~a)
        begin = steps[-1]+1 if len(steps) else -1
        last = 9*(i-1)
        if key=='E' and begin<last:
            continue
        if key not in 'DE':
            if begin<0 or begin>=last or begin//9 not in s:
                continue
            prices = d['hour_c'][:i,:,j].ravel()
            idx = np.flatnonzero(np.isfinite(prices[begin:]))+begin
            if not len(idx) or idx[0]!=begin:
                continue
            c = prices[idx]
            if key in 'AG':
                if j not in q.first[3:] or key=='A' and (len(c)<2 or c[-1]<=max(c[:-1])):
                    continue
            elif key in 'BI':
                start = 1
                if key=='B':
                    below = np.flatnonzero(c[1:]<=c[0])
                    if not len(below):
                        continue
                    start = below[0]+2
                over = np.flatnonzero(c[start:]>c[0])
                if not len(over) or idx[over[0]+start]<last:
                    continue
            elif key in 'CJ':
                if not q.valid[j]:
                    continue
                owners = old&p.valid&q.valid
                if key=='C':
                    owners &= s[begin//9]
                def beats(m):
                    low = (q.x[j],-j)<(q.x[m],-m)
                    need = max((q.x[m],-m),(p.x[m],-m))
                    return low and (p.x[j],-j)>need
                if not any(beats(m) for m in np.flatnonzero(owners)):
                    continue
        trace[j] = 1
        order = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
        team = np.zeros_like(old)
        team[order[old[order]][:2]] = True
        team[j] = True
        return team
