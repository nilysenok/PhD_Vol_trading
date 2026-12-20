"""Cross-group recipient versus original shock."""
import numpy as np
from k12dev import NAMES,past,cap
from book import Rule,shock
from rules81 import SECTORS
GROUPS=list(zip('ABC','XYZ'))
PAIRS=[(k,v,0.) for k,v in GROUPS]
IND=[next((g for g in SECTORS if k in g.split()),k) for k in NAMES]
SIX=np.isin(NAMES,'SBER VTBR MOEX LKOH NVTK TATN'.split())


def select(z,a,b):
    js=np.flatnonzero(a&(z < -2))
    if not len(js):
        return None,None
    src=js[z[js].argmin()]
    ids=np.flatnonzero(b(src)&(z>=-2)&(z < -1))
    return src,ids[z[ids].argmin()] if len(ids) else None


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    x,s,e=shock(ref,np.where(p.present[:,:,1:3].all(2),c,np.nan))
    l=cap(p,3)
    busy=p.low[:,:,2]*p.volume[:,:,2]>=cap(p,2)
    full=np.isfinite(x).all(1)
    m=np.median(x,axis=1,keepdims=True)
    spread=np.median(abs(x-m),axis=1,keepdims=True)*1.4826
    calm=(spread<=past(spread,60,120))[:,0]
    sector=np.array(IND)
    flags={k:np.zeros_like(e) for k in 'ABCXYZ'}
    for d in np.flatnonzero(full&((s>0)&(l>0)).all(1)):
        z=x[d]/s[d]
        big=np.argsort(np.argsort(-l[d],kind='stable'))<8
        elig=np.isin(sector,SECTORS)&(x[d]<m[d])&calm[d]
        for (u,v),(a,b) in zip(GROUPS,[(SIX,lambda j:~SIX),(big&busy[d],lambda j:~big&busy[d]),
                                       (elig,lambda j:elig&(sector!=sector[j]))]):
            src,dst=select(z,a,b)
            if src is not None:
                flags[v][d,src]=True
            if dst is not None:
                flags[u][d,dst]=True
    return {k:Rule(ref,x,s,flags[a]|flags[b],flags[k],np.full_like(x,np.inf),c,3,9,budget='pool')
            for a,b in GROUPS for k in (a,b)}


def detail(p,a):
    out={}
    for k,b in GROUPS:
        common=(a[k]['q']>0).any(1)&(a[b]['q']>0).any(1)
        net=a[k]['net'].sum(0)
        out[k]=dict(dates=[common[:p.split].sum(),common[p.split:].sum()],
                    minimum=min(net[np.array(IND)!=g].sum() for g in IND)/100)
    return out
