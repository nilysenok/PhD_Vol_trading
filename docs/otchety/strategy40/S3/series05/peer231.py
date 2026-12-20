import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.meeting:
        return p.base
    if key=='D':
        return pick(p)
    from daily3 import view
    prior = view(d,i-1)
    one,two = set(prior.first[:3]),set(p.first[:3])
    if (len(one)!=3 or len(two)!=3 or len(one&two)!=2 or not one<=set(p.first)
            or not two<=set(prior.first)):
        return
    who, = two-one
    gone, = one-two
    if who not in p.passed-old:
        return
    def position(replace):
        seq = sorted(prior.first,key=lambda j:(-(p.x[j] if j in replace else prior.x[j]),j))
        return seq.index(who)<3
    grow = p.x[who]>prior.x[who]
    fall = prior.x[gone]>p.x[gone]
    allowed = True
    if key=='A':
        allowed = grow and position({who})
    elif key=='G':
        allowed = grow and (p.x[who],-who)>(prior.x[gone],-gone)
    elif key in 'BI':
        allowed = (prior.x[who],-who)>(p.x[gone],-gone) and fall and (key=='I' or not grow)
    elif key in 'CJ':
        allowed = grow and fall
        if key=='C':
            allowed &= not position({who}) and not position({gone}) and position({who,gone})
    if not allowed:
        why[who] = 4
        return
    why[who],why[gone] = 1,2
    seq = p.first[:3]
    if key=='F':
        seq = [prior.first[2]]+[v for v in seq if v!=prior.first[2]]
    return set([j for j in seq if j in p.passed][:3])
