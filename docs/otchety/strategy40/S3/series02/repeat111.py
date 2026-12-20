"""Model timing on observables and enforce repetition constraints on actual fills."""
import sys
import s3stage as s
import numpy as np
import rules111,peer111,phase
from unittest.mock import patch


def signals(g,n):
    s.demand(n==111,'number')
    data = {'K0':g['k'],'K1':g['k']}
    for key in 'ABCH':
        x,y = (mod.model(g,key) for mod in (rules111,peer111))
        np.testing.assert_array_equal(x,y,err_msg=key)
        data[key] = x
    return data


def book(f,g,signal,key,delays):
    if key in ('K0','K1'):
        return s.book70(f,g,signal,key,delays)
    with patch.object(s.r.author70,'_Queue',rules111.queue(g,key)), \
         patch.object(s.r.peer70,'PositionQueue',peer111.queue(g,key)):
        return s.book70(f,g,g['k'],key,delays)


def setup(stack):
    stack.enter_context(patch.object(s.series,'signals',signals))
    stack.enter_context(patch.object(s.r,'book',book))
    stack.enter_context(patch.object(s.series,'decompose',phase.decompose))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
