"""Independent account reconstruction for the closing comparisons."""
import numpy as np
import pandas as pd
from .verify_more import flags
from .legs import audit_sum


def verify136(p,sig):
    y,z=flags(p)
    p.va,p.vb=y,z
    for k in 'ABCD':
        assert np.array_equal(y|z,sig[k+'signal'])
        assert np.allclose(p.close[p.first:,:,1],sig[k+'anchor'],equal_nan=True)
    def typical(t):
        value=pd.DataFrame(p.low[:,:,t]*p.volume[:,:,t]).where(np.isfinite(p.close[:,:,53]))
        out=value*np.nan
        for key in value:
            q=value[key].dropna()
            starts=pd.Series(q.index,index=q.index).shift(19).reindex(value.index).ffill().shift()
            out[key]=q.rolling(20).median().reindex(value.index).ffill().shift().where(starts>=value.index-40)
        return out.to_numpy()[p.first:]
    p.ratio=np.nan_to_num(typical(25)/typical(2)).clip(0,1)


def legs136(p,sig,key,b,cfg,funds,legs,oracle):
    from audit import amount,integer
    y,z=p.va,p.vb
    both=y&z
    verified=[]
    for i,leg in enumerate(legs):
        h=dict(sig)
        h[key+'accept']=[y&~z,z,both][i]
        if key=='B' and i==0:
            h[key+'weight']=p.ratio
        cap=funds.copy()
        if key=='C' and i>0:
            cap[both]//=2
        spec=(3 if i==2 else 2,10 if i==1 else 25,'once' if i==1 and key=='A' else 'target','past')
        verified.append(oracle(p,h,key,leg,cfg,cap,spec))
    for rows in zip(*legs):
        money=0
        for i,v in enumerate(rows):
            a=amount(v['o'],int(v['q']),0 if i==1 and key=='A' else cfg.bp)
            money+=integer(a)+integer(a/2000)
        assert money<=funds[v['day'],v['j']]
    return audit_sum(p,b,cfg,legs,verified)
