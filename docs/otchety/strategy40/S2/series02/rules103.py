"""Yesterday final mark against two preceding continuous-session anchors."""
import numpy as np
from book import Rule
from .daily import lag
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def band(x):
    w=np.lib.stride_tricks.sliding_window_view(x[:-1],50,axis=0)
    avg=np.full_like(x,np.nan)
    std=avg.copy()
    avg[50:]=w.mean(2)
    std[50:]=w.std(2,ddof=1)
    return avg-2.5*std,std


def rules(p):
    price=dict(A=p.close[:,:,51],B=np.median(p.close[:,:,46:52],axis=2),D=p.close[:,:,53])
    level={k:np.log(v/p.market[:,51,3,None]) for k,v in price.items()}
    thresholds={k:band(v) for k,v in level.items()}
    ok=np.logical_and.reduce([np.isfinite(v)&(thresholds[k][1]>0) for k,v in level.items()])
    mask={k:ok&(v<thresholds[k][0]) for k,v in level.items()}
    mask['C']=mask['D']&(price['D']<price['A'])&(level['A']>=thresholds['D'][0])
    out={}
    for k,e in mask.items():
        name='D' if k=='C' else k
        ref=lag(price[name])
        low,sd=thresholds[name]
        use=lag(e)==1
        out[k]=Rule(ref,lag(level[name]-low),lag(sd),use,use,np.full_like(ref,np.inf),ref,1,10)
    return out
