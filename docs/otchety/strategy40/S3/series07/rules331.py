import numpy as np

LIVE = "ABCDEFGIJ"


def flags(x,m):
    down,up=m<0,m>0
    if min(down.sum(),up.sum())<12 or np.var(m)<=1e-18:
        return set()
    factor=m-m.mean()
    beta=np.round((factor@(x-x.mean()))/(factor@factor),9)
    bad=np.round(x.sum()-beta*m.sum(),12)<0
    less=(x[up]>0).sum()<(x[down]>0).sum()
    def fail(y,erase=False):
        if erase:
            y=np.delete(y,np.argmax(y))
        return np.sign(y).sum()<=0
    rules=dict(A=fail(x[down]),D=fail(x),G=beta>=1,
               B=less and bad,E=bad and fail(x),I=beta<=0,
               C=fail(x[down],True),F=fail(x,True),J=beta>=1)
    return {k for k,v in rules.items() if v}


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    team=p.base.copy()
    if i<64:
        return team
    px=d['c'][i-64:i]
    valid=(d['fresh'][i-64:i]&np.isfinite(px)&(px>0)).all(0)
    if valid.sum()<9:
        return team
    owner=key in 'CFJ'
    for j in np.flatnonzero(team&valid&(held[-1]==owner)):
        if owner and (not len(p.first) or j!=p.first[0]):
            continue
        take=np.r_[j,np.flatnonzero(valid&(np.arange(17)!=j))]
        r=(px[1:,take]/px[:-1,take]-1).round(12)
        x,m=r[:,0],np.median(r[:,1:],axis=1).round(12)
        if (not owner or x[-1]<0) and key in flags(x,m):
            team[j]=False
            trace[j]=1
    return team
