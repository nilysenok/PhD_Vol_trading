import math
import numpy as np
from daily3 import pick

LIVE = 'ACD'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if key=='F':
        return p.base if p.meeting else None
    if p.meeting:
        s.clear()
        s['step'] = 0
    if not s:
        return
    request = p.base-old
    if key in ('A','D'):
        output = old&p.base
        if len(actual)<3:
            names = sorted(request-actual)
            if s['step']==0:
                names = [j for j in p.first if j in names]
            elif key=='A':
                names = [j for j in p.first if j in pick(p) and j in names and p.y.get(j,0)>1]
            if names:
                y = names[0]
                output.add(y)
                why[y] = 1 if not s['step'] else 2
                s['step'] += 1
    elif key=='B' or key=='E':
        output = set(old)
        if not request:
            output = p.base
        elif len(old)<3:
            output.add(min(request))
        else:
            def price(j):
                a,b = d['hour_o'][i-1,[0,2],j]
                return math.log(b/a) if math.isfinite(a+b) else None
            def penalty(x,y):
                a,b = price(x),price(y)
                if key=='E':
                    return 0
                return np.round(abs(a-b),12) if None not in (a,b) else math.inf
            _,x,y = min((penalty(j,q),j,q) for j in old-p.base for q in request)
            output = (old-{x})|{y}
            if (x,y)!=(min(old-p.base),min(request)):
                why[x] = 3
    else:
        problems = (actual-p.base)|{j for j in actual&old if j not in p.active or not d['fresh'][i-1,j]}
        if problems:
            for j in problems:
                why[j] = 4
            return
        output = p.base
    if output==p.base:
        s.clear()
    if output!=old or p.meeting:
        return output
