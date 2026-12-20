"""Verify order conditions without invoking the signal generator."""
import numpy as np
import pandas as pd
from .verify import impulses,block,check,validate


def up(p):
    z,s,fall=next(impulses(p))
    x=pd.DataFrame(p.close[:,:,45]).shift()
    band=x.rolling(50)
    return z,s,block(p,fall)&((x>band.mean()+band.std())&(band.std()>0)).values


def verify159(p,sig):
    z,s,e=up(p)
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==1)
        if k=='D':
            assert not sig[k+'anchor'].any()
        else:
            assert np.allclose(sig[k+'anchor'],p.close[p.first:,:,45]*.9986,equal_nan=True)
