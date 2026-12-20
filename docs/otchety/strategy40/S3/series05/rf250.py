"""Expose the fixed cumulative risk-free accrual to 250 after verifying the original daily gate."""
from unittest.mock import patch
import sys
import numpy as np
from flow5 import s
import combo5,archive243


def confirm(c,fresh,rf,passed):
    assert np.isfinite(rf).all() and c.shape==fresh.shape==passed.shape
    assert len(c)==len(rf)
    for j in range(c.shape[1]):
        ix = np.flatnonzero(fresh[:,j])
        end,start = ix[63:],ix[:-63]
        assert not passed[ix[:63],j].any()
        q = c[end,j]/c[start,j]-1.
        rate = np.expm1(rf[end]-rf[start])
        np.testing.assert_array_equal(q>rate,passed[end,j])
        for a,b in zip(start,end):
            lhs = c[b,j]/c[a,j]-1
            rhs = np.expm1(rf[b]-rf[a])
            assert (lhs>rhs)==passed[b,j]
    return int(fresh.sum())


def setup(stack):
    archive243.setup(stack)
    old_rank = combo5.dated148.r.rank
    old_compare = combo5.live3.compare
    cache = {}
    def rank(n,f,g):
        assert n==250
        q = confirm(f.close,f.fresh,f.rf,f.passed)
        print('RATE_CHECK',q,flush=True)
        cache['rf'] = f.rf.copy()
        return old_rank(n,f,g)
    def compare(n,d,g,core,key,lag):
        return old_compare(n,dict(d,rf=cache['rf']),g,core,key,lag)
    stack.enter_context(patch.object(combo5.dated148.r,'rank',rank))
    stack.enter_context(patch.object(combo5.live3,'compare',compare))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
