import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    keep=set(p.base)
    i=p.day
    if i<64:
        return keep
    z=d['c'][i-64:i].T
    pool=np.flatnonzero(d['fresh'][i-64:i].all(0)&np.isfinite(z).all(1)&(z.min(1)>0))
    if len(pool)<9:
        return keep
    prices=z[pool]
    mean=prices[:,:-1].mean(1)
    scores=np.round(prices[:,-1]/mean,12)
    bounds=np.round(1+np.mean(abs(prices[:,:-1]-mean[:,None]),axis=1)/mean,12)
    top=sorted(range(len(pool)),key=lambda t:(-scores[t],pool[t]))[:2]
    def path(r):
        x=prices[r]
        return np.round(np.log(x[-20:]/x[-21:-1])*10**12).astype(int).tolist()
    for r,j in enumerate(pool):
        if j not in keep or bool(held[-1,j])!=(key in 'BEI'):
            continue
        neighbor=next(t for t in top if t!=r)
        u,v=path(r),path(neighbor)
        big=scores[r]>bounds[r]
        together=[x for x,y in zip(u,v) if min(x,y)>0]
        if key in 'ADG':
            if r not in top or max(u)<=0 or max(v)<=0:
                continue
            crowd=all(sum(x>0 for x in seq)<2*len(together) for seq in (u,v))
            both=big and scores[neighbor]>bounds[neighbor]
            drop=dict(A=both and crowd,D=both,G=crowd)[key]
        elif key in 'BEI':
            if np.round(z[j][-2],12)<=np.round(z[j][-1],12):
                continue
            solo=any(sum(u[t:t+5])>0>=sum(v[t:t+5]) for t in range(0,20,5))
            drop=dict(B=big and not solo,E=big,I=not solo)[key]
        else:
            recent=sum(u[15:])
            if recent<=0 or sum(u[10:15])>=recent:
                continue
            gains=sum(sorted(together,reverse=True)[:2])
            erased=len(together)>1 and gains>=round(np.log(scores[r]/bounds[r])*10**12)
            drop=dict(C=big and erased,F=big,J=len(together)>1 and gains>=recent)[key]
        if drop:
            keep.remove(j)
            trace[j]=1
    return keep
