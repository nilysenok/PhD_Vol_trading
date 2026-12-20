import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.old=old
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from daily3 import view


def rise(d,i,j):
    return all(d['fresh'][i-1:i+1,j]) and np.round(d['c'][i,j],12)>np.round(d['c'][i-1,j],12)


def trigger(d,p,kind,j,at,held,fills):
    t=p.day-1
    first=at//9
    occupied=set(np.nonzero(held[-1])[0])
    names=p.old&p.base-occupied
    if kind=='A':
        if len(occupied)==1 and len(names)==2 and t>first:
            prev=view(d,t)
            if (names|{j})<=set(prev.first)&set(p.first) and all(
                    p.x[j]<p.x[z] and prev.x[z]<prev.x[j] for z in names):
                return names
        return None
    if not all(d['fresh'][t-1:t+1,j]) or rise(d,t,j):
        return None
    for z in sorted(names):
        if kind=='B':
            if t==first or np.round(d['c'][t,j],12)==np.round(d['c'][t-1,j],12):
                return None
            if not all(d['fresh'][first:p.day,j]) or not all(d['fresh'][first:p.day,z]):
                continue
            def record(k):
                a=np.round(d['c'][first,k],12)
                return next((r for r in range(first+1,p.day) if np.round(d['c'][r,k],12)>a),None)
            if record(j) is None and record(z)==t:
                return np.round(d['c'][first,j],12)
        else:
            seq=d['hour_k'][:p.day,:,z].ravel()
            if seq[-1]:
                switch=next((x for x in range(at,len(seq)) if seq[x] and not seq[x-1]),None)
                if switch is not None and switch//9==t and all(seq[switch:]):
                    return z


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    if kind=='C':
        return rise(d,t,j) and rise(d,t,mark)
    if kind=='B':
        return d['fresh'][t,j] and np.round(d['c'][t,j],12)>mark
    return (mark|{j})<=set(p.first) and all(p.x[z]<p.x[j] for z in mark)
