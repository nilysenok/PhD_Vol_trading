from decimal import Decimal as D,localcontext
import pytest
import numpy as np
from precise import compile_dd,dd,verify
from model import search

@pytest.fixture(scope='module')
def lib():
    return compile_dd()


def test_exp(lib):
    with localcontext() as ctx:
        ctx.prec=50
        for v in [-900.,-26.5,-21.6,-.5,-.001,0.,.5,.9,1.1,2.7,50.4]:
            out=np.zeros(2)
            lib.sample(v,out)
            assert abs(dd(out)/D(2)**D(v)-1)<D('1e-26')


def test_precision(lib):
    L=np.array([[.2,0.,0.],[.8,.4,.4],[0.,1.,2.],[2.,1.,0.],[1.,0.,1.]])
    d,rows,c=search(L,[2,3],.22)
    for k in (d['best_upper'],d['best_lower']):
        assert k>=0
        high=verify(lib,L,L.min(axis=1),c,k,.22)
        for key in ['loss','info','dual','max_lhs']:
            assert abs(float(high[key])-rows[k][key])<1e-12
