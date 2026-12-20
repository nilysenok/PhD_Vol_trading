"""Reconcile signal cash accounting to the unmodified signed daily book."""
import numpy as np
from unittest.mock import patch
import live3
import rules171
import cash70
import sys


def reconcile(n,d,g,core,key,lag):
    assert n==171
    x = base(n,d,g,core,key,lag)
    cash = cash70.account(g['o'],g['c'],g['div'],x['held'])
    for j in range(17):
        t,a,b,q,fee = rules171.stream(d,x['held'],x['fills'],j)
        for k,raw in (('G',a+b+q),('C',fee)):
            perday = np.bincount(t//9,weights=raw,minlength=len(d['row']))
            np.testing.assert_allclose(perday*17/3,cash[k][:,j],rtol=0,atol=1.e-12)
    return x


base = live3.compare


def setup(stack):
    live3.setup(stack)
    stack.enter_context(patch.object(live3,'compare',reconcile))


if __name__=='__main__':
    live3.s.main(int(sys.argv[1]),sys.argv[2],setup)
