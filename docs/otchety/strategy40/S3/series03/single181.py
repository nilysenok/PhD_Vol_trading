"""One submitted purchase per fresh trend under each newly granted right."""
import sys
import numpy as np
from contextlib import contextmanager
from unittest.mock import patch
import live3
from live3 import s,author70,peer70,dated148

run = live3.compare
baseline = dated148.book


@contextmanager
def restrict(first):
    class OneShot(author70._Queue):
        def __init__(self,m):
            super().__init__(m)
            self.free = np.zeros(m,bool)
            self.once = self.free.copy()

        def close(self,t,valid,state,right,entry,exit_,orders):
            if t==first:
                self.free = right.copy()
            self.free &= right
            self.once &= state&right
            super().close(t,valid,state,right,entry,exit_,orders)
            stop = (orders>0)&self.once&~self.free
            self.buy_at[stop] = -1
            orders[stop] = 0
            self.once |= orders>0

    class Single(peer70.PositionQueue):
        def observe_close(self,t,overnight):
            if t==0:
                self.spent = set()
                self.exempt = set()
            if t==first:
                self.exempt = set(np.flatnonzero(self.right[t]))
            self.exempt = {j for j in self.exempt if self.right[t,j]}
            self.spent = {j for j in self.spent if self.state[t,j] and self.right[t,j]}
            super().observe_close(t,overnight)
            for j in np.flatnonzero(self.orders[t]>0):
                if j in self.spent-self.exempt:
                    self.buy_at[j] = -1
                    self.orders[t,j] = 0
                else:
                    self.spent.add(j)

    with patch.object(author70,'_Queue',OneShot),patch.object(peer70,'PositionQueue',Single):
        yield


def compare(n,d,g,core,key,lag):
    if key=='B':
        with restrict(np.flatnonzero(d['row'])[0]*9):
            return run(n,d,g,core,key,lag)
    return run(n,d,g,core,key,lag)


def book(f,g,signal,key,lag):
    if key=='B':
        with restrict(np.flatnonzero(f.row)[0]*9):
            return baseline(f,g,signal,key,lag)
    return baseline(f,g,signal,key,lag)


def setup(stack):
    stack.enter_context(patch.object(live3,'compare',compare))
    stack.enter_context(patch.object(dated148,'book',book))
    live3.setup(stack)


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
