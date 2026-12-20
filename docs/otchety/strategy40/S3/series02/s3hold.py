"""Hold existing inventory after loss of k. Cancel any unfilled purchase once k is gone."""
import sys
import s3stage as s
import numpy as np
from unittest.mock import patch
import phase


def signals(g,n):
    modules = [s.importlib.import_module(prefix+str(n)) for prefix in ('rules','peer')]
    a,b = (m.plan(g) for m in modules)
    s.demand(set(a)==set(b) and set('ABC')<=set(a),'keys')
    for key in a:
        np.testing.assert_array_equal(a[key],b[key],err_msg=key)
    return dict(a,K0=g['k'],K1=g['k'])


def queues(g):
    class Prevent(s.r.author70._Queue):
        def close(self,idx,valid,state,right,entry,exit_,orders):
            super().close(idx,valid,state,right,entry,exit_,orders)
            stop = ~g['k'][idx]
            self.buy_at[stop] = -1
            orders[stop & (orders>0)] = 0

    class Cancel(s.r.peer70.PositionQueue):
        def observe_close(self,time,overnight):
            # A flat instrument must still have its original trend to keep a buy.
            old = self.state[time].copy()
            try:
                self.state[time] &= self.position | g['k'][time]
                super().observe_close(time,overnight)
            finally:
                self.state[time] = old

    return patch.object(s.r.author70,'_Queue',Prevent),patch.object(s.r.peer70,'PositionQueue',Cancel)


def book(f,g,signal,key,delays):
    if key in ('K0','K1'):
        return s.book70(f,g,signal,key,delays)
    one,two = queues(g)
    with one,two:
        w,x,d = s.book70(f,g,signal,key,delays)
    s.demand(not ((x['orders']>0)&~g['k']).any(),'order')
    i,j = np.nonzero(x['fills']>0)
    known = i-1-(i%9!=0)
    s.demand(g['k'][known,j].all(),'fill after break')
    return w,x,d


def parts(f,g,x,w):
    out = phase.decompose(f,g,x,w)
    gain = np.zeros_like(g['o'])
    for j in range(gain.shape[1]):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        sell = np.r_[g['o'][t[1:],j]+g['div'][t[1:],j],g['c'][t[-1],j]]
        gain[t,j] = np.log(sell/g['o'][t,j])*100/3
    np.testing.assert_allclose((gain*x['held']).sum(),w.G.sum()*100/17,rtol=0,atol=1e-8)
    out['interval_pp'] = gain
    out['rights'] = g['right']
    return out


def setup(stack):
    stack.enter_context(patch.object(s.series,'signals',signals))
    stack.enter_context(patch.object(s.r,'book',book))
    stack.enter_context(patch.object(s.series,'decompose',parts))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
