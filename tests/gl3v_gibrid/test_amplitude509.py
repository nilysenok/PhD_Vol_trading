import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug507_509 import amplitude,levels,kernel


def test_reversal():
    for h in (1,5,22):
        a = np.ones((1,252))*3
        np.testing.assert_allclose(amplitude(a,None,h),3.)
    rev = np.exp(np.arange(252)%2)[None,:]
    f = amplitude(rev,None,1)
    assert f[0,1]>f[0,2]
    np.testing.assert_allclose(f[0,2],np.exp((np.log(rev)*kernel(1)).sum()))


def test_signed_inertia():
    for slope in [-.01,.01]:
        y = np.exp(slope*np.arange(251,-1,-1))[None,:]
        for h in (1,5,22):
            a = amplitude(y,None,h)
            np.testing.assert_allclose(a[0,2]/a[0,0],np.exp(slope*h))
            np.testing.assert_allclose(a[0,1]/a[0,0],np.exp(np.pi*(slope*h)**2/4))


def test_unseen():
    p = pd.DataFrame(dict(ticker=0,date=pd.date_range('2015-01-01',periods=255),
             rv=np.arange(1.,256.),jump=0.))
    x = levels(p,p,22,amplitude)[0]
    p.loc[253:,'rv'] *= 10.
    np.testing.assert_array_equal(x[:254],levels(p,p,22,amplitude)[0][:254])
