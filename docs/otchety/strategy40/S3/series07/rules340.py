import numpy as np

LIVE = "ABCDEFGIJ"


def flags(d,i,j):
    if i<254:
        return set()
    idx=np.array([i-254,i-253,i-23,i-22,i-2,i-1])
    c=d['c'][idx]
    o,z=d['hour_o'][i-1],d['hour_c'][i-1]
    pool=(d['fresh'][idx]&np.isfinite(c)&(c>0)).all(0)
    pool&=(np.isfinite(o)&np.isfinite(z)&(o>0)&(z>0)).all(0)
    if not pool[j] or pool.sum()<9:
        return set()
    pool[j]=False
    year,month=[np.median((c[-2:,pool]/x[:,pool]-1).round(12),axis=1).round(12)
                for x in (c[:2],c[2:4])]
    change=(c[-1,j]/c[-2,j]-1).round(12)
    from rules334 import shape
    own=np.rint(np.log(z[:,j]/o[:,j])*1.e12).astype(np.int64)
    shifts=np.rint(np.log(z[:,pool]/o[:,pool])*1.e12).astype(np.int64)
    common=(2*np.median(shifts,axis=1)).astype(np.int64)
    down=shape(own)[0]
    up=shape(-own)[0]
    fall=shape(common)[0]
    a=min(year)>0 and month[1]<0<=month[0]
    b=max(year)<0 and month[1]>0>=month[0]
    f=month[0]>0>=month[1]
    tests=dict(A=a and down,D=a,G=down,
               B=not (b and up),E=not b,I=not up,
               C=f and fall,F=f,J=fall)
    return {k for k,v in tests.items() if v and (
        True if k in 'ADG' else (change<=0 if k in 'BEI' else change>0))}


def decide(d,p,key,s,old,held,fills,trace):
    keep=p.base.copy()
    for j in np.flatnonzero(p.base&(held[-1]==(key not in 'BEI'))):
        if key in flags(d,p.day,j):
            keep[j]=False
            trace[j]=1
    return keep
