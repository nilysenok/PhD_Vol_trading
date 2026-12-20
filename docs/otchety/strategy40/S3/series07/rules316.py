import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    pair=d['metals'][i-1:i+1]
    if not pair[:,0].all():
        return p.base.copy()
    prior,now=(pair[:,10:14]>0).sum(axis=1)>=3
    c=d['c'][i-7:i].round(12)
    if key in 'ADG':
        ok=d['fresh'][i-6:i].all(0)&~held[-1]
        local=c[-1]>c[-6:-1].max(0)
        factor=prior and not now
    elif key in 'BEI':
        ok=d['fresh'][i-7:i].all(0)&held[-1]&(c[-1]<c[-2])
        local=c[-2]>c[:-2].max(0)
        factor=prior or not now
    else:
        pool=d['fresh'][i-3:i].all(0)
        ok=pool&~held[-1]&(pool.sum()>=9)
        diff=(np.diff(c[-3:],axis=0)>0)[:,pool].sum(1)
        local=diff[0]*2<=pool.sum()<diff[1]*2
        factor=prior and now
    flag=local if key in 'DEF' else factor if key in 'GIJ' else local&factor
    remove=p.base&ok&flag
    trace[remove]=1
    return p.base&~remove
