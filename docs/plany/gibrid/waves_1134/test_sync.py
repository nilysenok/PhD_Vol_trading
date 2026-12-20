"""Missing slots, actual zeros, shifted own time and causal novelty."""
import numpy as np
from . import sync as a, check_sixth as b


def test():
    rng=np.random.default_rng(349)
    days=np.arange(80)
    minute=np.tile(np.arange(600,1101,10),80)
    date=np.repeat(days,51)
    close=100*np.exp(rng.normal(0,.01,len(minute)))
    close[1]=close[0]
    keep=minute!=720
    inputs=minute[keep],close[keep],date[keep],days,12
    x=a.slots(*inputs)
    a.check(x,b.slots(*inputs))
    assert x[0,0]==0 and np.isnan(x[:,11:13]).all() and np.isnan(x[12]).all()
    r=rng.normal(0,.01,(80,50,17))
    r[rng.random(r.shape)<.14]=np.nan
    r[0]=0.
    r[1]=.004
    r[2]=-.003
    r[3,:,8:]=np.nan
    for data in [r,r[:38]]:
        z=a.daily(data)
        a.check(z,b.daily(data))
        a.check(a.causal(z),b.causal(b.daily(data)))
        np.testing.assert_allclose(z[:,1,0],[1,-1,-1,1,1],atol=1e-12)
        np.testing.assert_allclose(z[:,2,0],[1,1,1,1,1],atol=1e-12)
        assert np.isnan(z[:,3]).all() and np.isnan(a.causal(z)[:,:22]).all()
    print('PASS artificial days, slot masks, sign, clock, causality')


if __name__=='__main__':
    test()
