import numpy as np

LIVE = "ABCDEFGIJ"


from peer330 import check_one


def review(d,p,key,s,old,held,fills,trace):
    result=set(p.base)
    owners=p.base.intersection(np.flatnonzero(held[-1]))
    t=p.day-1
    def move(z,h):
        op=d['hour_o'][h,0,z]
        cl=d['hour_c'][h-1,8,z]
        if np.isfinite(op) and np.isfinite(cl) and min(op,cl)>0:
            return np.sign(np.round(op,12)-np.round(cl,12))
    for j in p.base:
        if (j in owners)!=(key in 'BEI'):
            continue
        basket=owners-{j}
        if not check_one(d,t+1,j,basket,'G'):
            continue
        weekly=check_one(d,t+1,j,basket,'A')
        if key in 'ADG':
            a,b=d['hour_c'][t-4:t+1,:,j],d['hour_o'][t-4:t+1,:,j]
            if not np.isfinite([a,b]).all() or min(a.min(),b.min())<=0:
                continue
            local=sum(round(np.log(x/y)*10**12) for x,y in zip(a[:,8],b[:,0]))<=0
        elif key in 'BEI':
            gaps=[move(z,t) for z in owners]
            if None in gaps:
                continue
            local=move(j,t)<0 and gaps.count(-1)>1
        else:
            gaps=[move(j,t),move(j,t-1)]
            if None in gaps:
                continue
            local=sum(gaps)==2
        conditions=dict(A=weekly or local,B=weekly and local,C=weekly and local,
                        D=weekly,E=weekly,F=weekly,G=local,I=local,J=local)
        if conditions[key]:
            trace[j]=1
            result.remove(j)
    return result
