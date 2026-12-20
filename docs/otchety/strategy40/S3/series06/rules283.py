import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from daily3 import frame


def tail(d,j,t):
    return d['c'][:t+1,j][d['fresh'][:t+1,j]][-127:]


def entry(d,p,key,j,buy,held,fills):
    i = p.day-1
    if not p.valid[j] or i<=buy//9:
        return None
    if key=='C':
        if j in p.first[:3]:
            return None
        while i>buy//9:
            q = frame(d,i)
            if not q.valid[j]:
                return None
            if j not in q.first[:3]:
                break
            p = q
            i -= 1
        if j not in p.first[:3] or i<=buy//9:
            return None
    q = frame(d,i)
    if not q.valid[j] or p.x[j]<=q.x[j]:
        return None
    c = tail(d,j,i)
    if len(c)<127 or c[0].round(12)<=c[1:].max().round(12):
        return None
    if key=='A':
        return c[0] if c[-1].round(12)<c[-2].round(12) else None
    a = np.flatnonzero(p.first==j)[0]
    if key=='B':
        if a and a<len(q.first) and q.first[a]==j:
            return c[0],p.first[a-1]
    else:
        x=p.x.copy()
        x[j]=(c[-1]/c[0]).round(12)
        top=np.argsort(np.where(p.valid,-x,np.inf),kind='stable')[:3]
        if j not in top:
            return True


def recover(d,p,key,j,sale,level):
    t = p.day-1
    if not d['fresh'][t,j]:
        return False
    value=d['c'][t,j]
    if key=='A':
        return value.round(12)>level.round(12)
    if key=='B':
        old,rival=level
        return p.valid[rival] and (value/old).round(12)>p.x[rival]
    c=tail(d,j,t)
    return len(c)==127 and value.round(12)>c[:-1].max().round(12)
