"""One dynamic decision per session, two position schedules and two cash books."""
from unittest.mock import patch
import sys
import numpy as np
import live3
from live3 import s
import phase,extra,money,rules180,peer180

original = live3.compare


def compare(n,d,g,core,key,lag):
    return original(n,dict(d,lag=lag[1]),g,core,key,lag)


def scale(g,x,key,lag):
    u,v = (mod.size(g,x,key,lag) for mod in (rules180,peer180))
    for one,two in zip(u,v):
        np.testing.assert_array_equal(one,two,err_msg=key+' size')
    w,checks = u
    np.testing.assert_array_equal(w>0,x['held'])
    assert np.isin(w,[0.,.5,2/3,1.]).all() and (w>0).sum(1).max()<=3
    diff = np.diff(w,axis=0,prepend=0.)
    assert not ((diff>0)&~g['right']).any()
    assert not diff[~np.isfinite(g['o'])].any()
    if key=='A':
        assert not ((diff>0)&(x['fills']==0)).any()
        for i,j in np.argwhere((x['fills']==1)&(w==.5)):
            t = i//9-1
            prev = np.flatnonzero(x['reasons'][t]==1)
            assert len(prev)==1 and diff[t*9+lag[1]-1,prev[0]]==-.5
    return dict(weight=w,rebalance=diff,topups=checks)


def setup(stack):
    stack.enter_context(patch.object(live3,'compare',compare))
    live3.setup(stack)
    regular = s.book70
    parts = phase.decompose
    def book(f,g,signal,key,lag):
        w,x,d = regular(f,g,signal,key,lag)
        if key in ['A','B','E']:
            x.update(scale(g,x,key,lag))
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
