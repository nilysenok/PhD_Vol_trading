import numpy as np
from checkday3 import tape
from detail3 import twice


def sample():
    d = {k:np.concatenate([v,v]) for k,v in tape().items()}
    d['row'] = np.arange(len(d['row']))>=140
    d['fresh'][:] = True
    d['hour_c'] = np.repeat(d['c'][:,None,:],9,axis=1)
    rng = np.random.default_rng(42)
    d['hour_o'] = d['hour_c']*rng.uniform(.97,1.03,d['hour_c'].shape)
    return d


def test_future():
    d = sample()
    d['hour_c'][160:178,0,1:8] = np.nan
    expected = twice(165,d)
    for i in [140,145,166,185,279]:
        short = {k:v[:i+1].copy() for k,v in d.items()}
        for k in ('hour_c','hour_o','c','hh'):
            short[k][i] = np.nan
        for v,w in zip(expected,twice(165,short)):
            for k in v:
                np.testing.assert_array_equal(v[k][:i+1],w[k])


def test_erase():
    d = sample()
    d['passed'][:] = True
    d['hh'][:] = 1
    d['hour_c'][:] = d['hour_o'][:] = 100
    d['c'][:] = 100
    d['hour_o'][139,5,0] = 90
    r,m,x = twice(165,d)
    assert x['A'][140,0] and not x['robust'][140,0]
    assert x['robust'][140,1]
    d['hour_o'][139,5,0] = np.nan
    assert not twice(165,d)[2]['A'][140,0]
