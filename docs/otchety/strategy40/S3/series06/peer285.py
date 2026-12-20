import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from daily3 import view


def stance(f,j):
    return int(f.price[:1]==[j])+2*int(f.pace[:1]==[j])


def trigger(d,p,kind,j,at,held,fills):
    if j not in p.y:
        return None
    if kind=='C':
        choices = [z for z in p.y if z not in p.base and p.y[z]>p.y[j] and p.x[z]>p.x[j]]
        if choices:
            return max(choices,key=lambda z:(p.x[z],-z))
    elif at//9<p.day-1:
        prior=view(d,p.day-1)
        if j not in prior.y:
            return None
        if kind=='A':
            if (max(prior.price.index(j),p.price.index(j),prior.pace.index(j))<3
                    and p.pace.index(j)>=3):
                return 1
        elif stance(prior,j)==3 and stance(p,j) in (1,2):
            return 3-stance(p,j)


def ready(d,p,kind,j,at,mark):
    if kind=='C':
        return j in p.y and mark in p.y and p.y[j]>p.y[mark] and p.x[j]>p.x[mark]
    return stance(p,j)==(3 if kind=='A' else mark)
