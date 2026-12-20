import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    f=d['balances'][i]
    if not (f[16] if key in 'GIJ' else f[5] if key in 'CF' else f[0]):
        return p.base.copy()
    if key in 'ADG':
        if (key=='A' and not (f[4]>0 and f[3]<0)) or (key=='D' and f[1]>=0):
            return p.base.copy()
        q=d['c'][i-2:i].round(12)
        deny=(~held[-1])&d['fresh'][i-2:i].all(0)&np.isfinite(q).all(0)&(q[1]>0)&(q[1]<q[0])
    elif key in 'BEI':
        if key!='I' and f[1]>=0:
            return p.base.copy()
        deny=held[-1]&p.valid
        if key=='B' and f[3]>0 and p.first.size:
            deny[p.first[0]]=False
    else:
        if (key=='C' and f[4]*f[8]>=0) or (key=='F' and f[1]*f[6]>=0):
            return p.base.copy()
        if p.full.sum()<9:
            return p.base.copy()
        deny=held[-1]&p.full&(p.y<1)&(p.x<np.median(p.x[p.full]))
    trace[deny&p.base]=1
    return p.base&~deny
