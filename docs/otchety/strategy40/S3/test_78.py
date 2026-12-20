import numpy as np
from cross78 import signals
from peer78 import remove


def test_component():
    rng = np.random.default_rng(42)
    rows = list(zip(rng.normal(size=46),rng.normal(size=(46,16))))
    assert remove(rows[:-1],rows[-1],1)==remove(rows[:-1],rows[-1],1,True)
    tied = [(0,r) for r in np.vstack((np.eye(16),-np.eye(16)))]
    assert remove(tied,rows[-1],1) is None


def test_cross():
    n = 130
    rng = np.random.default_rng(48)
    c = 100+np.cumsum(rng.normal(size=(9*n,17))*.1,axis=0)
    c[500,15] = np.nan
    args = dict(o=c,c=c,k=c>100,end=np.arange(9*n)%9==8,lag_index=rng.uniform(90,110,n),aligned=np.ones(n,bool))
    x = signals(args,78)
    y = signals({k:v[:-90] if len(v)>n else v[:-10] for k,v in args.items()},78)
    for k in y:
        np.testing.assert_array_equal(x[k][:-90],y[k])
