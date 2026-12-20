import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def active(d,v):
    return set(np.nonzero(d['hour_k'][v][-1])[0])


def rising(d,v,pool):
    return any(d['fresh'][v-1,z] and d['fresh'][v,z] and
               np.round(d['c'][v,z],12)>np.round(d['c'][v-1,z],12) for z in pool&active(d,v))


def trigger(d,p,kind,j,at,held,fills):
    t=p.day-1
    if kind=='A':
        people=set(np.where(held[9*t-1])[0])
        if len(people)==3 and people<=active(d,t-1) and people&active(d,t)=={j}:
            return people
    elif kind=='B':
        if len(active(d,t))<=8<len(active(d,t-1)) and all(d['fresh'][t-1:t+1,j]):
            if np.round(d['c'][t-1,j],12)>np.round(d['c'][t,j],12):
                return 1
    elif d['fresh'][t,j] and np.round(d['hour_o'].reshape(-1,17)[at,j],12)>np.round(d['c'][t,j],12):
        outside=set(range(17))-p.base
        if all(all(d['fresh'][t-2:t+1,z]) for z in outside):
            if rising(d,t-1,outside) and not rising(d,t,outside):
                return outside


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    if kind=='A':
        return mark<=active(d,t) and all(d['fresh'][t,z] for z in mark)
    if kind=='B':
        return len(active(d,t))>=9 and rising(d,t,{j})
    return rising(d,t,mark-p.base)
