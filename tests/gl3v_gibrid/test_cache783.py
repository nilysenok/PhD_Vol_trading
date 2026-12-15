import numpy as np
import pytest
from models_v2.gl3v.gibrid import cache783 as r


def test_key():
    d=np.array(['2015-01-03','2015-01-04'],dtype='datetime64[D]')
    names=list('ABC')
    codes={r.key(tag,'Q',h,n,x,c) for tag in ['full','T2019'] for h in (1,5,22)
           for n in (names,names[::-1]) for x in (d,d+1) for c in ('a','b')}
    assert len(codes)==48


def test_read():
    data=np.arange(85,dtype='<i8')
    packed=r.gzip.compress(data.tobytes())
    class Blob:
        def read_bytes(self):
            return packed
    code=r.digest(data.tobytes())
    assert r.read(Blob(),code,1).shape==(1,17,5)
    with pytest.raises(ValueError):
        r.read(Blob(),code,2)
    with pytest.raises(ValueError):
        r.read(Blob(),'0'*64,1)
    packed=packed[:-1]
    with pytest.raises(EOFError):
        r.read(Blob(),code,1)
