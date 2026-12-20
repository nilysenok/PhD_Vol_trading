import importlib
import numpy as np
import pytest
from states import expand


def example(days=95):
    gen = np.random.default_rng(42)
    n = 9*days
    c = 100+np.cumsum(gen.normal(0,.27,n))
    o = c + gen.normal(0,.16,n)
    c[113:115] = np.nan
    o[113:115] = np.nan
    return o, np.maximum(o,c)+.05, np.minimum(o,c)-.05, c, np.arange(n)%9 == 8


def compare(number, data):
    o,h,l,c,end = data
    k = (np.arange(len(c))%37)<15
    a,b = [importlib.import_module(prefix+str(number)).signals(*data)
           for prefix in ('rules','peer')]
    assert set(a)==set(b) and set('ABC')<=set(a)
    for name in a:
        for i,j in zip(a[name],b[name]):
            np.testing.assert_array_equal(i,j)
    direct, check = [expand(o,c,k,end,z,peer) for z,peer in ((a,False),(b,True))]
    for key in direct:
        np.testing.assert_array_equal(direct[key],check[key])
        holes = np.flatnonzero(np.isnan(c))
        assert np.all(direct[key][holes]==direct[key][holes-1])
    return direct


@pytest.mark.parametrize('number', [71])
def test_prefix(number):
    data = example()
    full = compare(number,data)
    short = compare(number,[arr[:-180] for arr in data])
    for key in full:
        np.testing.assert_array_equal(full[key][:-180], short[key])
    assert len({full[k].tobytes() for k in 'ABC'})==3


def test_sen_and_votes():
    o,h,l,c,end = example(10)
    c[:] = np.exp(.01*np.arange(len(c)))
    o[:] = c*1.12
    out = compare(71,(o,c*1.2,c*.9,c,end))
    assert not out['A'].any() and not out['C'].any()
    c[-1] *= 1.04
    o[63:] = c[63:]
    out = compare(71,(o,c*1.2,c*.9,c,end))
    assert out['A'][-1] and out['C'][-1]
    c[8*9+4] = np.nan
    assert not compare(71,(o,c*1.2,c*.9,c,end))['C'][-1]


def test_rank():
    o,h,l,c,end = example(10)
    for n in (4,5):
        c[:] = 1.
        c[18:36]=2.
        c[18:18+n] = 1.
        out = compare(71,(o,h,l,c,end))
        assert out['B'][35] == (n==4)
