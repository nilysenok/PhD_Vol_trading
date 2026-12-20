"""Small exactly representable inputs, no recorded data."""
import warnings
from collections import Counter
import numpy as np


def probe():
    rng=np.random.default_rng(429)
    flags=Counter()
    total=0
    worst=0.
    first=None
    for n in range(60,2001):
        for m in (1,2,4,8,13,16,17):
            a=rng.integers(-32,33,size=(m,n),dtype=np.int64)
            b=rng.integers(-32,33,size=n,dtype=np.int64)
            expected=np.sum(a*b,axis=1,dtype=np.int64)/128.
            x=a.astype(float)/8.
            y=b.astype(float)/16.
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter('always')
                observed=x@y
            if messages and not first:
                first=(n,m)
            flags.update(str(e.message) for e in messages)
            assert np.isfinite(observed).all()
            assert np.array_equal(expected,np.einsum('ij,j->i',x,y))
            worst=max(worst,max(abs(observed-expected)))
            total+=len(observed)
    print(total,worst,first,flags)
    assert worst==0.


if __name__=='__main__':
    probe()
