import sys
import importlib
from unittest.mock import patch
import numpy as np
import s3rating as r


def schedule(n,data):
    one,two = [importlib.import_module(p+str(n)).schedule(data) for p in ('rules','peer')]
    a,e = one
    assert a.keys()==e.keys()==two[0].keys()==two[1].keys()
    for key in a:
        np.testing.assert_array_equal(a[key],two[0][key])
        np.testing.assert_array_equal(e[key],two[1][key])
        assert not a[key][~data['row']].any() and a[key].sum(1).max()<=3
        assert not ((a[key][1:]!=a[key][:-1]).any(1)&~e[key][1:]).any()
    return a,e


def rank(n,f,g):
    days = f.ds.to_numpy(dtype='datetime64[D]').astype(int)
    d = dict(hh=f.hh,c=f.close,k=f.on.astype(bool),passed=f.passed,row=f.row,
             week=(days+3)//7,month=g['month'][::9],fresh=f.fresh)
    out,moves = schedule(n,d)
    return out,moves,np.flatnonzero(f.row)


def clock(right):
    return np.r_[0,np.cumsum((right[1:]!=right[:-1]).any(1))]


base = r.s.book70


def book(f,g,signal,key,delays):
    if key not in ('K0','K1'):
        g = dict(g,month=clock(g['right']))
    return base(f,g,signal,key,delays)


def setup(stack):
    stack.enter_context(patch.object(r,'rank',rank))
    stack.enter_context(patch.object(r.s,'book70',book))
    r.setup(stack)


if __name__=='__main__':
    r.s.main(int(sys.argv[1]),sys.argv[2],setup)
