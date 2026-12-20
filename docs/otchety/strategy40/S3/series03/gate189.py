"""One partial confirmation preserves ownership but blocks pending and future entries."""
from contextlib import contextmanager
from unittest.mock import patch
import sys
import numpy as np
import detail3
from flow3 import s
import author70,peer70


@contextmanager
def restrict(block):
    class Hold(author70._Queue):
        def opening(self,t,price,right,fills):
            self.buy_at[block[t]] = -1
            super().opening(t,price,right,fills)

        def close(self,t,valid,state,right,entry,exit_,orders):
            super().close(t,valid,state,right,entry,exit_,orders)
            stop = (orders>0)&block[t]
            orders[stop] = 0
            self.buy_at[stop] = -1

    class Wait(peer70.PositionQueue):
        def fill_opening(self,t):
            self.buy_at[(self.buy_at==t)&block[t]] = -1
            super().fill_opening(t)

        def observe_close(self,t,overnight):
            row = self.right[t].copy()
            try:
                self.right[t] &= self.position|~block[t]
                super().observe_close(t,overnight)
            finally:
                self.right[t] = row

    with patch.object(author70,'_Queue',Hold),patch.object(peer70,'PositionQueue',Wait):
        yield


def setup(stack):
    detail3.setup(stack)
    regular = s.book70
    collect = detail3.twice
    cache = {}
    def twice(n,d):
        r,m,t = collect(n,d)
        cache.update(t)
        return r,m,t
    def book(f,g,signal,key,lag):
        if key not in cache:
            return regular(f,g,signal,key,lag)
        if key=='B':
            denied = np.repeat(cache[key]==2,9,axis=0)
            with restrict(denied):
                w,x,details = regular(f,g,signal,key,lag)
            assert not (x['orders'][denied]>0).any() and not (x['fills'][denied]>0).any()
        else:
            w,x,details = regular(f,g,signal,key,lag)
        x['reasons'] = cache[key]
        return w,x,details
    stack.enter_context(patch.object(detail3,'twice',twice))
    stack.enter_context(patch.object(s,'book70',book))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
