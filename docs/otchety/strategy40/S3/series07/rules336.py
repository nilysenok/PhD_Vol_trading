import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    if i<23:
        return p.base.copy()
    px=d['c'][i-23:i]
    ok=(d['fresh'][i-23:i]&(px>0)&np.isfinite(px)).all(0)
    if ok.sum()<9:
        return p.base.copy()
    r=np.rint((px[-2:,ok]/px[:2,ok]-1)*1e12).astype(np.int64)
    center=np.median(r,axis=1)
    high,low=r.max(1),r.min(1)
    wider=high[1]-low[1]>high[0]-low[0]
    tighter=high[1]-low[1]<high[0]-low[0]
    down,up=center-low,high-center
    lead=r[0]==high[0]
    lost=r[1]<high[1]
    stale=r[1]-center[1]<=r[0]-center[0]
    rule=dict(A=wider and down[1]>down[0] and up[1]<=up[0],D=wider,G=lost,
              B=lead&wider&(low[1]<low[0])&(high[1]<=high[0]),E=lead&wider,I=lead&lost,
              C=tighter&stale,F=tighter,J=lost)
    mask=np.zeros(17,bool)
    mask[ok]=rule[key]
    mask&=p.base&((~held[-1]) if key in 'ADG' else held[-1])
    trace[mask]=1
    return p.base&~mask
