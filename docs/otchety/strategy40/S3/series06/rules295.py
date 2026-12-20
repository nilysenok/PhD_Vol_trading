import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.days=s.setdefault('days',{})
    p.days[p.day]=(p.base.copy(),p.init or p.meeting)
    return apply(d,p,key,s.setdefault('breaks',{}),old,held,fills,trace,entry,recover)


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    t,h=divmod(buy,9)
    if i<=t or d['month'][i-1]==d['month'][i] or not p.days[i-1][0][j] or not p.prev[j]:
        return None
    if key=='A':
        if p.valid[j] and (j not in p.first[:3] or not p.passed[j]):
            return True
        return None
    if not d['fresh'][i-1:i+1,j].all():
        return None
    last,now=d['c'][i-1:i+1,j].round(12)
    if key=='B':
        price=d['hour_o'][t,h,j].round(12)
        return last if last>price>=now else None
    when=next(u for u in range(i-1,-1,-1) if p.days[u][1])-1
    if d['fresh'][when,j]:
        price=d['c'][when,j].round(12)
        if price>now:
            return max(price,last)


def recover(d,p,key,j,sale,level):
    if key=='A':
        return j in p.first[:3] and p.passed[j]
    c=d['c'][p.day-1,j].round(12)
    return d['fresh'][p.day-1,j] and (c>level or (c==level and key=='B'))
