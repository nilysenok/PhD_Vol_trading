import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    lead=s.get('lead')
    s['lead']=p.lead
    eligible=d['fresh'][i-3:i].all(0)
    if eligible.sum()<9:
        return p.base.copy()
    x,y,z=d['c'][i-3:i]
    past=(y/x).round(12)
    now=(z/y).round(12)
    med,mid=np.median(past[eligible]),np.median(now[eligible])
    start=2*((past>1)&eligible).sum()>eligible.sum()
    end=2*((now>1)&eligible).sum()>eligible.sum()
    left,right=d['fx'][i-1:i+1]
    seen=left[0] and right[0]
    if key in 'ADG':
        where=held[-1]
        local=(past>1)&(now<=mid)&(not start)&end
        outside=bool(seen and left[1]==1 and right[1]==1)
    elif key in 'BEI':
        where=~held[-1]
        local=(past<=1)&(now>mid)&start&end
        outside=bool(seen and left[1]==1 and right[1]==-1)
    else:
        where=(past<med)&(now<mid)
        local=bool(lead is not None and eligible[lead] and past[lead]>med and now[lead]<=mid)
        outside=bool(seen and left[1]*right[1]<0)
    cause=local if key in 'DEF' else outside if key in 'GIJ' else local&outside
    stop=p.base&eligible&where&cause
    trace[stop]=1
    return p.base & ~stop
