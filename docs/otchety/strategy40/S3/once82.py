"""A second execution control with at most one entry per continuous eligibility."""
import sys
import numpy as np
from unittest.mock import patch
import phase
import series
import extra
import author70
import peer70

original = series.r.book


class Single(author70._Queue):
    def __init__(self,count):
        super().__init__(count)
        self.submitted = np.zeros(count,bool)

    def close(self,idx,valid,state,right,entry,exit_,orders):
        self.submitted &= state&right
        super().close(idx,valid&~(self.submitted&~self.held),state,right,entry,exit_,orders)
        self.submitted |= orders>0


class Once(peer70.PositionQueue):
    def observe_close(self,time,overnight):
        if not hasattr(self,'seen'):
            self.seen = set()
        super().observe_close(time,overnight)
        self.seen.intersection_update(np.flatnonzero(self.state[time]&self.right[time]))
        for j in np.flatnonzero(self.orders[time]>0):
            if j in self.seen:
                self.orders[time,j] = 0
                self.buy_at[j] = -1
            self.seen.add(j)


def signals(g,n):
    s = phase.signals(g,n)
    for key in 'ABC':
        s[key+'2'] = s[key]
    s['K2'] = s['K1']
    return s


def book(f,g,signal,key,delays):
    if key.endswith('2'):
        with patch.object(author70,'_Queue',Single),patch.object(peer70,'PositionQueue',Once):
            return original(f,g,signal,key,delays)
    return original(f,g,signal,key,delays)


if __name__=='__main__':
    with patch.object(series.r,'grid',extra.grid),patch.object(series,'signals',signals), \
         patch.object(series.r,'book',book),patch.object(series,'decompose',phase.decompose):
        series.main(82,sys.argv[1])
