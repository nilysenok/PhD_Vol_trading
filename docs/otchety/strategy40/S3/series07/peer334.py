import numpy as np

LIVE = "ABCDEFGIJ"


def shift(x):
    from fractions import Fraction
    mean=lambda seq:Fraction(sum(seq),len(seq))
    splits=[(mean(x[:j]),mean(x[j:])) for j in (3,4,5,6)]
    a,b=max(splits,key=lambda pair:abs(pair[1]-pair[0]))
    return b<a, b<min(a,0) and all(t<a for t in x[-3:]), b<a<mean(x[-2:])


def review(d,p,key,s,old,held,fills,trace):
    t=p.day-1
    result=set(p.base)
    common=key in 'CFJ'
    possible=p.base.intersection(np.flatnonzero(held[-1]))
    if t<2 or (not common and not possible) or (common and not p.base-possible):
        return result
    op=d['hour_o'][t-1:t+1]
    cl=d['hour_c'][t-1:t+1]
    good=np.isfinite(op)&np.isfinite(cl)&(op>0)&(cl>0)
    fields=np.flatnonzero(good.all(1).all(0))
    if common and len(fields)<9:
        return result
    voters=0
    for j in fields:
        if not common and (j not in possible or np.round(cl[1,8,j],12)>=np.round(cl[0,8,j],12)):
            continue
        past,recent=np.round(np.log(cl[:,:,j]/op[:,:,j])*10**12).astype(np.int64).tolist()
        drop=-sum(recent)
        span=max(past)-min(past)
        if common:
            if key=='C':
                voters+=shift(recent)[0]
            else:
                voters+=drop>(span if key=='J' else 0)
            continue
        if key in 'ADG':
            price=d['hour_c'][t-2,-1,j]
            if not (np.isfinite(price) and price>0 and np.round(price,12)<=np.round(cl[0,-1,j],12)):
                continue
            if not held[(t-1)*9+8,j]:
                continue
            reject=shift(recent)[1] if key=='A' else drop>(span if key=='G' else 0)
        elif key=='B':
            reject=not shift(recent)[2]
        else:
            reject=drop>=sum(past) if key=='E' else span<drop*2
        if reject:
            result.remove(j)
            trace[j]=1
    if common and voters>len(fields)//2:
        for j in p.base-possible:
            if j in fields:
                trace[j]=1
                result.remove(j)
    return result
