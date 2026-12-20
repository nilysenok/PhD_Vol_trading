import numpy as np

LIVE = "ABCDEFGIJ"


from interruption6 import apply


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


def entry(d,p,key,j,buy,held,fills):
    cost=d['hour_o'][buy//9,buy%9,j].round(12)
    last=d['hour_c'][p.day-1,8,j].round(12)
    if np.isfinite(last) and 0<last<cost:
        return cost


def recover(d,p,key,j,sale,level):
    t=p.day-1
    if key=='C':
        if t<=sale//9:
            return False
        mid=np.round([d['hour_c'][t-1,8,j],d['hour_o'][t,0,j],d['hour_c'][t,0,j]],12)
        return np.isfinite(mid).all() and 0<mid[0]<=level<min(mid[1:])
    path=d['hour_c'][t,:,j].round(12)
    start=sale%9 if sale//9==t else 0
    above=np.isfinite(path)&(path>level)
    found=np.flatnonzero(above[start:])
    return len(found)>0 and (key=='A' or above[start+found[0]:].all())
