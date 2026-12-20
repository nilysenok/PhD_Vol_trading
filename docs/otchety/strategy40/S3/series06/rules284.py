import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from daily3 import frame


def group(f,j):
    if f.valid[j]:
        return int(j in f.first[:3])+2*int(f.passed[j])


def path(d,p,j,first,origin,part=None):
    if group(p,j)!=3-origin:
        return None
    for t in range(p.day-2,first-1,-1):
        m = group(frame(d,t+1),j)
        if part is None and m in (1,2):
            part = m
        if m!=part or part is None:
            if m==origin and part is not None and t<p.day-2:
                return 3-part
            return None


def entry(d,p,key,j,buy,held,fills):
    i = p.day-1
    t,h = divmod(buy,9)
    if i<=t or not p.valid[j] or p.passed[j]:
        return None
    if key=='B':
        return path(d,p,j,t,3)
    q = frame(d,i)
    if not q.valid[j] or not q.passed[j]:
        return None
    if key=='A':
        return True if p.x[j]>q.x[j] else None
    return True if d['c'][i,j].round(12)>d['hour_o'][t,h,j].round(12) else None


def recover(d,p,key,j,sale,level):
    if not p.valid[j] or not p.passed[j]:
        return False
    t,h = divmod(sale,9)
    if key=='B':
        return path(d,p,j,t-1,0,level) is not None
    if key=='A':
        q=frame(d,p.day-1)
        return q.valid[j] and not q.passed[j] and p.x[j]>q.x[j]
    return d['c'][p.day-1,j].round(12)<d['hour_o'][t,h,j].round(12)
