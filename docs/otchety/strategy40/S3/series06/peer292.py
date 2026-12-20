import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from daily3 import view


def trigger(d,p,kind,j,at,held,fills):
    if at//9>=p.day-1:
        return None
    old=view(d,p.day-1)
    measured=set(p.first)&set(old.first)
    others=measured-p.prev-p.base
    if kind=='B':
        owned=p.base&set(np.nonzero(held[-1])[0])
        if not owned<=set(p.y)&set(old.y) or min(len(p.y),len(old.y))<=1:
            return None
        z=old.pace[-1]
        if (z in others and z==p.pace[0] and p.y[z]>p.y[j] and old.y[z]<old.y[j]
                and j==min(owned,key=lambda x:(p.y[x],-x))):
            return z
    elif kind=='A':
        if len(p.base)>1 and p.base<=measured and j==min(p.base,key=lambda x:(p.x[x],-x)):
            for z in p.first:
                if z in others&p.active and all(old.x[z]<old.x[a] and p.x[z]>p.x[a] for a in p.base):
                    return z
    elif j in measured:
        passed=others&(p.passed-old.passed)
        eligible=[z for z in passed if old.x[z]<old.x[j] and p.x[z]>p.x[j]]
        if len(eligible)==1:
            return eligible[0]


def ready(d,p,kind,j,at,mark):
    if kind=='B':
        return {j,mark}<=set(p.pace) and p.y[j]>p.y[mark]
    return {j,mark}<=set(p.first) and p.x[j]>p.x[mark]
