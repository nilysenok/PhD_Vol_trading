import numpy as np

LIVE = "ABCDEFGIJ"


def possible(d,t,j,k):
    if t<253:
        return False
    rows=[t-253,t-252,t-22,t-21,t-1,t]
    levels=d['c'][rows].T
    op=d['hour_o'][t].T
    px=d['hour_c'][t].T
    a=np.concatenate((levels,op,px),axis=1)
    good=d['fresh'][rows].all(0)&np.isfinite(a).all(1)&(a.min(1)>0)
    if not good[j]:
        return False
    good[j]=False
    if sum(good)<8:
        return False
    from peer334 import shift
    if k in 'CFJ':
        if np.round(levels[j,5]/levels[j,4]-1,12)<=0:
            return False
        hours=np.round(np.log(px[good]/op[good])*10**12)
        vector=np.median(hours,axis=0)*2
    else:
        if k in 'BEI' and np.round(levels[j,5]/levels[j,4]-1,12)>0:
            return False
        vector=np.round(np.log(px[j]/op[j])*10**12)
    falling=shift([int(v) for v in vector])[0]
    rising=shift([-int(v) for v in vector])[0]
    pool=levels[good]
    def move(left,right):
        return np.round(np.median(np.round(pool[:,right]/pool[:,left]-1,12)),12)
    slow=[move(0,4),move(1,5)]
    x,y=move(2,4),move(3,5)
    if k in 'ADG':
        return (k=='D' or falling) and (k=='G' or x>=0>y and all(v>0 for v in slow))
    if k in 'BEI':
        return not ((k=='E' or rising) and (k=='I' or x<=0<y and all(v<0 for v in slow)))
    return (k=='F' or falling) and (k=='J' or x>0>=y)


def review(d,p,key,s,old,held,fills,trace):
    keep=set(p.base)
    for j in p.base:
        if bool(held[-1,j])==(key in 'BEI'):
            continue
        if possible(d,p.day-1,j,key):
            trace[j]=1
            keep.remove(j)
    return keep
