import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    keep=set(p.base)
    if i<23:
        return keep
    z=d['c'][i-23:i].T
    pool=d['fresh'][i-23:i].all(0)&np.isfinite(z).all(1)&(z.min(1)>0)
    if pool.sum()<9:
        return keep
    a,b=np.round((z[pool,-2:]/z[pool,:2]-1)*10**12).T
    top0,top1=max(a),max(b)
    bot0,bot1=min(a),min(b)
    dem0,dem1=np.median(a),np.median(b)
    delta=top1-top0-(bot1-bot0)
    for j in p.base:
        if not pool[j] or bool(held[-1,j])==(key in 'ADG'):
            continue
        x=sum(pool[:j])
        high=b[x]==top1
        if key in 'ADG':
            drop=dict(A=delta>0 and dem1-dem0>bot1-bot0 and top1-top0<=dem1-dem0,
                      D=delta>0,G=not high)[key]
        elif key in 'BEI':
            drop=a[x]==top0 and dict(B=bot1<bot0 and top1<=top0 and delta>0,
                                      E=delta>0,I=not high)[key]
        else:
            drop=dict(C=delta<0 and b[x]-a[x]<=dem1-dem0,F=delta<0,J=not high)[key]
        if drop:
            keep.remove(j)
            trace[j]=1
    return keep
