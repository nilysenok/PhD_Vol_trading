import numpy as np

LIVE = "ABCDEFGIJ"


def low(d,i,j,active):
    from peer330 import fit
    ids=np.arange(i-1,i-132,-5)[::-1]
    pool={m:d['c'][ids,m] for m in range(17) if d['fresh'][ids,m].all()
          and np.isfinite(d['c'][ids,m]).all() and min(d['c'][ids,m])>0}
    if len(pool)<9 or not active|{j}<=pool.keys():
        return
    r={m:np.round(c[1:]/c[:-1]-1,12) for m,c in pool.items()}
    f=np.median(list(r.values()),axis=0)
    if np.std(f)<=1.e-9:
        return
    e={m:np.round(v-v.mean()-fit(f,v,True)*(f-f.mean()),12) for m,v in r.items()}
    inside=[]
    outside=[]
    for m in sorted(set(e)-{j}):
        z=fit(e[j],e[m])
        if z is None:
            return
        (inside if m in active else outside).append(z)
    return np.round(sum(inside)/len(inside),9)<np.round(sum(outside)/len(outside),9)


def test_one(d,t,k,j,active):
    from peer330 import check_one
    if t<131 or not active:
        return False
    prices=d['c'][t-64:t,j]
    if min(prices)<=0 or not np.isfinite(prices).all() or not all(d['fresh'][t-64:t,j]):
        return False
    z=prices[:-1]
    center=z.mean()
    hot=np.round(prices[-1]/center,12)>np.round(1+np.mean(abs(z-center))/center,12)
    if k not in 'ADG':
        subset=sorted(active|{j})
        if not d['fresh'][t-2:t,subset].all():
            return False
        levels=d['c'][t-2:t,subset]
        if (levels<=0).any() or not np.isfinite(levels).all():
            return False
        changes={q:np.round(d['c'][t-1,q]/d['c'][t-2,q]-1,12) for q in subset}
        own=changes.pop(j)
        if k in 'BEI':
            if np.round(np.median([own,*changes.values()]),12)<=0:
                return False
            less=low(d,t,j,active)
            if less is None:
                return False
            return (k!='E' and not less) or (k!='I' and own<=0)
        if own>=0 or np.round(np.mean(list(changes.values())),12)>=0:
            return False
    criterion,required=('A','G') if k in 'ADG' else ('C','J')
    if not check_one(d,t,j,active,required):
        return False
    if k in 'DF':
        return hot
    return (hot or k in 'GJ') and check_one(d,t,j,active,criterion)


def review(d,p,key,s,old,held,fills,trace):
    keep=set(p.base)
    owners=set(np.flatnonzero(held[-1]))&p.base
    for j in p.base:
        if (j in owners)==(key not in 'ADG') and test_one(d,p.day,key,j,owners-{j}):
            keep.remove(j)
            trace[j]=1
    return keep
