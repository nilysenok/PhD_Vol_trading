import numpy as np

LIVE = "ABCDEFGIJ"


def value(a,b,beta=False):
    x,y=a-a.mean(),b-b.mean()
    w=x@x
    if w<=len(x)*1e-18:
        return None
    if beta:
        return np.round((x@y)/w,9)
    z=y@y
    if z<=len(y)*1e-18:
        return None
    return np.round((x@y)/np.sqrt(w*z),9)


def choices(d,i,j,owned):
    if i<131 or not len(owned):
        return set()
    a=d['c'][i-131:i:5]
    ok=(d['fresh'][i-131:i:5]&(a>0)&np.isfinite(a)).all(0)
    if ok.sum()<9 or not ok[j] or not ok[owned].all():
        return set()
    with np.errstate(divide='ignore',invalid='ignore'):
        change=np.round(a[1:]/a[:-1]-1,12)
    change[:,~ok]=0
    factor=np.median(change[:,ok],axis=1)
    if factor.std()<=1.e-9:
        return set()
    other=np.flatnonzero(ok&~np.isin(np.arange(17),[j,*owned]))
    x=factor-factor.mean()
    y=change-change.mean(0)
    slopes=np.round(x@y/(x@x),9)
    err=np.round(y-x[:,None]*slopes,12)
    links=[value(err[:,j],err[:,k]) for k in owned]
    peers=[value(err[:,j],err[:,k]) for k in other]
    flags=set()
    if None not in peers+links:
        flags.add('G')
        if np.round(np.mean(links),9)>max(0,np.round(np.mean(peers),9)):
            flags.add('A')
        if slopes[j]>max(0,np.median(slopes[other])):
            flags.add('D')
    if len(owned)==2 and None not in links:
        growth=(a[-1,ok]/a[0,ok]).round(12)
        rank=np.full(17,np.nan)
        rank[ok]=growth
        if rank[j]<rank[owned].min():
            flags.add('I')
            if max(links)>abs(min(links)):
                flags.add('B')
            if slopes[j]>slopes[owned].max():
                flags.add('E')
    weak=change[:,owned].mean(1).round(12)<0
    early=np.arange(26)<13
    by=[phase&group for phase in (early,~early) for group in (weak,~weak)]
    if min(sum(m) for m in by)<4:
        return flags
    basket=err[:,owned].mean(1).round(12)
    c=[value(basket[m],err[m,j]) for m in by]
    if None in c:
        return flags
    flags.add('J')
    if c[2]>max(0,c[0]) and c[3]<=c[1]:
        flags.add('C')
    b=[value(factor[m],change[m,j],True) for m in by]
    if None not in b and b[2]>max(0,b[0]) and b[3]<=b[1]:
        flags.add('F')
    return flags


def decide(d,p,key,s,old,held,fills,trace):
    keep=p.base.copy()
    owners=np.flatnonzero(held[-1]&p.base)
    for j in np.flatnonzero(keep&~held[-1]):
        if key in choices(d,p.day,j,owners):
            keep[j]=False
            trace[j]=1
    return keep
