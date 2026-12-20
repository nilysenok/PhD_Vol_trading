"""Preserve ticket outcomes, check the exact saved arrays before dev4 emits a hash."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from flow5 import s
import dev4,combo5,queue5


MARKERS = ('rolled','denied','expired')


class VerifyIO:
    def __getattr__(self,name):
        return getattr(np,name)

    def savez_compressed(self,path,**arrays):
        label = Path(path).stem
        if label not in tuple('ABCDEFGIJ'):
            assert label in ('K0','K1','H')
            return np.savez_compressed(path,**arrays)
        delays = ('main','entry','exit','both') if label in 'ABC' else ('main',)
        required = {tag+'_'+name for tag in delays for name in MARKERS}
        for name in required:
            assert name in arrays and arrays[name].dtype==bool
            assert arrays[name].shape==arrays['state'].shape
        np.savez_compressed(path,**arrays)
        with np.load(path,allow_pickle=False) as fresh:
            assert required<=set(fresh.files)
            for name in required:
                copy = fresh[name]
                assert copy.dtype==arrays[name].dtype
                np.testing.assert_array_equal(copy,arrays[name],err_msg=label+name)


def setup(stack):
    latest = {}
    def capture(n,d,g,core,key,lag):
        result = queue5.compare(n,d,g,core,key,lag)
        latest[key,lag] = {field:result[field] for field in MARKERS}
        return result
    combo5.setup(stack)
    stack.enter_context(patch.object(combo5.live3,'compare',capture))
    old = s.book70
    def book(f,g,signal,key,delays):
        w,x,details = old(f,g,signal,key,delays)
        if key in tuple('ABCDEFGIJ'):
            marks = latest[key,tuple(delays)]
            assert set(marks)==set(MARKERS)
            x.update(marks)
        return w,x,details
    stack.enter_context(patch.object(s,'book70',book))
    stack.enter_context(patch.object(dev4,'np',VerifyIO()))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
