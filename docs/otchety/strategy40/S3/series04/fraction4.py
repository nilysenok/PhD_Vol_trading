"""Half slots preserve the number of open instruments and actual queue history."""
from unittest.mock import patch
import importlib
import sys
import numpy as np
from flow4 import s
import live3,gate4,dev4,phase,extra,money

original = live3.compare


def compare(n,d,g,core,key,lag):
    return original(n,dict(d,lag=lag),g,core,key,lag)


def scale(n,g,x,key,lag):
    mod,peer = [importlib.import_module(tag+str(n)) for tag in ('rules','peer')]
    first = mod.size(g,x,key,lag)
    second = peer.size(g,x,key,lag)
    assert len(first)==len(second)==3
    for u,v in zip(first,second):
        np.testing.assert_array_equal(u,v,err_msg=key+' size')
    w,up,down = first
    np.testing.assert_array_equal(w>0,x['held'])
    assert np.isin(w,[0.,.5,1.]).all() and (w>0).sum(1).max()<=3
    diff = np.diff(w,axis=0,prepend=0.)
    assert not ((diff>0)&~g['right']).any()
    assert not diff[~np.isfinite(g['o'])].any()
    assert not (up&down).any()
    return dict(weight=w,rebalance=diff,topups=up,reductions=down)


def setup(stack):
    n = int(sys.argv[1])
    stack.enter_context(patch.object(live3,'compare',compare))
    gate4.setup(stack)
    stack.enter_context(patch.object(s.series,'calc',dev4.calc))
    regular,parts = s.book70,phase.decompose
    def book(f,g,signal,key,lag):
        w,x,d = regular(f,g,signal,key,lag)
        if key in tuple('ABCDEF'):
            x.update(scale(n,g,x,key,lag))
            x.update(nominal_P=w.P,nominal_G=w.G,nominal_C=w.C)
            w,trades,d = money.book(f,g,x['weight'],x)
            x['episodes'] = trades
        return w,x,d
    def split(f,g,x,w):
        if 'weight' not in x:
            return parts(f,g,x,w)
        return dict(extra.decompose(f,g,dict(held=x['weight']),w),trades=x['episodes'])
    stack.enter_context(patch.object(s,'book70',book))
    stack.enter_context(patch.object(phase,'decompose',split))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
