import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    valid,final,first,weekday,dom,_=d['fomc'][p.day]
    if key in 'ABC' and not (valid and final):
        return set(p.base)
    if key in 'DEF' and (not valid or first or final or weekday not in (2,3)):
        return set(p.base)
    if key=='G' and (weekday!=2 or dom not in range(1,8)):
        return set(p.base)
    owned=set(np.flatnonzero(held[-1]))
    modes=set()
    if key in 'ADG':
        modes=p.base-owned
    else:
        weak=set()
        for j in owned&p.base:
            op,cl=np.round([d['hour_o'][p.day-1,0,j],d['hour_c'][p.day-1,8,j]],12)
            if not np.isfinite([op,cl]).all() or min(op,cl)<=0:
                continue
            if op>cl:
                weak.add(j)
            if key in 'BEI':
                prior=np.round(d['hour_c'][p.day-2,8,j],12)
                if np.isfinite(prior) and 0<prior<cl:
                    if np.round(op/prior,12)>max(1,np.round(cl/op,12)):
                        modes.add(j)
        if key in 'CFJ' and len(owned)==2 and weak==owned:
            modes=p.base-owned
    for j in modes:
        trace[j]=1
    return p.base-modes
