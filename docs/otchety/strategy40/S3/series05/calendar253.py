"""Provide signed calendar days only in the dated 253 wrapper."""
from unittest.mock import patch
import sys
import numpy as np
from flow5 import s
import combo5,archive243


def days(dates):
    ticks = np.asarray(dates,dtype='datetime64[D]').astype(int)
    assert (np.diff(ticks)>0).all()
    return ticks


def setup(stack):
    archive243.setup(stack)
    old_rank = combo5.dated148.r.rank
    old_compare = combo5.live3.compare
    cache = {}
    def rank(n,f,g):
        assert n==253
        cache['calendar'] = days(f.ds)
        assert len(cache['calendar'])==len(f.fresh)
        assert cache['calendar'][-1]==np.datetime64('2021-12-30').astype(int)
        return old_rank(n,f,g)
    def compare(n,d,g,core,key,lag):
        return old_compare(n,dict(d,calendar=cache['calendar']),g,core,key,lag)
    stack.enter_context(patch.object(combo5.dated148.r,'rank',rank))
    stack.enter_context(patch.object(combo5.live3,'compare',compare))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
