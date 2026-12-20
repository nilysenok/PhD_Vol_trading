import sys
import numpy as np
from unittest.mock import patch
import s3hold as h
import rules122,peer122


def signals(g,n):
    h.s.demand(n==122,'round')
    first,second = (m.features(g) for m in (rules122,peer122))
    for a,b in zip(first,second):
        np.testing.assert_array_equal(a,b)
    g['regime'],g['dip'] = first[3:]
    return h.signals(g,n)


def parts(f,g,x,w):
    return dict(h.parts(f,g,x,w),regime=g['regime'][f.row],dip=g['dip'][f.row])


def setup(stack):
    h.setup(stack)
    stack.enter_context(patch.object(h.s.series,'signals',signals))
    stack.enter_context(patch.object(h.s.series,'decompose',parts))


if __name__=='__main__':
    h.s.main(int(sys.argv[1]),sys.argv[2],setup)
