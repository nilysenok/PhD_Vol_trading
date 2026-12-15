"""K757. Exact rational terminal laws for a civil proxy."""
import numpy as np
from . import queue744 as c,queue753 as f

RULES='AEWUH'


def marks(grid):
    result=f.flags(grid)
    if (result.sum(-1)>1).any():
        raise ValueError('overlap')
    return result


def probability(cells,rate,labels,hs=c.H):
    count=[1]+[0]*(max(hs)-1)
    mass={h:[0]*3 for h in hs}
    den=1
    for j,key in enumerate(cells):
        a,b=rate[key]
        assert 0<=a<=b and b>0
        den*=b
        gap=b-a
        for h in hs:
            update=a*count[h-1]
            mass[h]=[x*b+(update if hit else 0) for x,hit in zip(mass[h],labels[j])]
        count=[count[0]*gap]+[u*gap+v*a for u,v in zip(count[1:],count)]
    return {h:(mass[h],sum(count[:h]),den) for h in hs}


def empirical(s,old,h,A):
    if len(old)<=h:
        return A
    starts=old[:-h]
    delta=old[h:]-starts
    dist,multiplicity=np.unique(delta,return_counts=True)
    label=marks(s[:,None]+dist)
    total=(label*multiplicity[None,:,None]).sum(1)
    den=len(starts)
    num=total.copy()
    size=np.full(len(s),den)
    for k in range(7):
        mask=c.weekday(s)==k
        near=delta[c.weekday(starts)==k]
        weight=(dist[:,None]==near).sum(1)
        num[mask]+=den*(label[mask]*weight[None,:,None]).sum(1)
        size[mask]*=1+len(near)
    assert np.max(size)<2**53
    return num/size[:,None]


def rates(old,cut,mode,count):
    union=np.unique(np.concatenate(old))
    if not len(union) or union[-1]>=cut:
        raise ValueError('prefix')
    a=1 if mode=='U' else 17*len(union)*count+22*sum(map(len,old))
    b=1 if mode=='U' else 17*len(union)*(len(union)+22)
    K=7 if mode=='W' else 14
    def totals(grid):
        return np.bincount(c.cell(grid)%K,minlength=K)
    return [(a*int(2*k+1),b*int(2*n+2)) for k,n in
            zip(totals(union),totals(np.arange(union.min(),cut)))]*(14//K)


def issue(days,s,cut):
    old=[x[x<cut] for x in days]
    grid=s[:,None]+np.arange(1,67)
    cells=c.cell(grid)
    tags=marks(grid)
    idx=np.cumsum(cells<5,axis=1)
    A={h:tags[np.arange(len(s)),(idx==h).argmax(1)].astype(float) for h in c.H}
    cache={}
    out={h:[] for h in c.H}
    for x in old:
        key=x.tobytes()
        if key not in cache:
            cache[key]={h:empirical(s,x,h,A[h]) for h in c.H}
        values=[cache[key]]
        for mode in 'WUH':
            key=mode,0 if mode=='U' else len(x)
            if key not in cache:
                R=rates(old,cut,mode,len(x))
                result={h:np.empty_like(A[h]) for h in c.H}
                for j,(row,labels) in enumerate(zip(cells.tolist(),tags.tolist())):
                    for h,(num,tail,den) in probability(row,R,labels).items():
                        result[h][j]=[(n+tail*int(t))/den for n,t in zip(num,A[h][j])]
                cache[key]=result
            values.append(cache[key])
        for h in c.H:
            out[h].append(np.stack([A[h]]+[v[h] for v in values]))
    return tags,{h:np.stack(a,axis=2) for h,a in out.items()}


def centered(a,j):
    k,l=[i for i in range(3) if i!=j]
    return a[...,j]-(a[...,k]+a[...,l])*.5


def losses(P,events,j):
    actual=events.astype(float)
    return (P[...,j]-actual[...,j])**2,(centered(P,j)-centered(actual,j))**2
