"""Persist ticket evidence, prohibit rights outside H in all four real queues."""
import sys
from unittest.mock import patch
import numpy as np
from flow6 import s
import livecheck3
import archive243
import queue5


def compare(n,d,g,core,key,lag):
    a = queue5.compare(n,d,g,core,key,lag)
    assert not (a['team']&~core[0]).any()
    assert not ((a['fills']>0)&~core[0].repeat(9,axis=0)).any()
    return a


def check(n,d,keys,cuts):
    with patch.object(livecheck3,'compare',compare):
        livecheck3.check(n,d,keys=keys,cuts=cuts)


def setup(stack):
    archive243.setup(stack)
    old = archive243.combo5.live3.compare
    def guard(n,d,g,core,key,lag):
        result = old(n,d,g,core,key,lag)
        assert not (result['team']&~core[0]).any()
        assert not ((result['fills']>0)&~core[0].repeat(9,axis=0)).any()
        return result
    stack.enter_context(patch.object(archive243.combo5.live3,'compare',guard))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
