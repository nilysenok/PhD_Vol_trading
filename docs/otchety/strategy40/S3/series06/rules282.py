import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from daily3 import frame


def entry(d,p,key,j,buy,held,fills):
    i = p.day-1
    if i<=buy//9 or not p.valid[j]:
        return None
    q = frame(d,i)
    if not q.valid[j]:
        return None
    now = np.flatnonzero(p.first==j)[0]
    was = np.flatnonzero(q.first==j)[0]
    if key=='A':
        return True if was<3<=now else None
    if key=='B':
        above = np.intersect1d(q.first[was+1:],p.first[:now])
        return above if now-was==2 and len(above)==2 else None
    others = np.flatnonzero(held[-1])
    others = others[others!=j]
    if len(others) and p.valid[others].all() and (p.x[others]>p.x[j]).all():
        if np.diff(d['c'][i-1:i+1,j].round(12))[0]>0:
            return others


def recover(d,p,key,j,sale,level):
    if key=='A':
        return j in p.first[:3]
    if not (p.valid[j] and p.valid[level].all() and p.x[j]>p.x[level].max()):
        return False
    if key=='B':
        return True
    q = frame(d,p.day-1)
    return (q.valid[j] and q.valid[level].all()
            and round(p.x[j]-p.x[level].max(),12)>round(q.x[j]-q.x[level].max(),12))
