"""Cross-sectional risk redistribution without increasing capital."""
import numpy as np
import pandas as pd
from k12dev import past
from book import Rule,shock
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def prior(e):
    total=np.vstack([np.zeros((1,e.shape[1])),e.cumsum(0)])
    return total[:-1]-total[np.maximum(0,np.arange(len(e))-120)]


def weights(risk,mask):
    ranks=pd.DataFrame(np.where(mask,risk,np.nan)).rank(axis=1,ascending=False).to_numpy()
    return np.nan_to_num(ranks)/(mask.sum(1,keepdims=True)+1)


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    x,s,e=shock(ref,np.where(p.present[:,:,1:3].all(2),c,np.nan))
    a=past(abs(x),60,120)
    b=past(np.log(p.high[:,:,9]/p.low[:,:,9]),20,40)
    v=(1+prior(e&(e.sum(1,keepdims=True)>=4)))/(2+prior(e))
    mask=e&np.isfinite(a+b)
    return {k:Rule(ref,x,s,mask,mask,np.full_like(x,np.inf),c,3,9,budget='pool',weight=weights(r,mask))
            for k,r in zip('ABCD',(a,b,v,np.ones_like(x)))}
