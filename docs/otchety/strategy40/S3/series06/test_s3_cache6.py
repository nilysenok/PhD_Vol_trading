import numpy as np
import pytest
import flow6
from assemble6 import cached,HERE


def test_cache6():
    calls = []
    def lookup(n,folder,fields):
        calls.append((n,folder))
        return {'A':{'rights':np.ones((2,2),bool),'state':np.zeros((2,2),bool)}}
    pick = cached(271,lookup)
    assert set(pick(271,HERE,['rights'])['A'])=={'rights'}
    with pytest.raises(ValueError):
        pick(271,HERE,['state'])['A']['state'][0,1] = True
    with pytest.raises(AssertionError):
        pick(271,HERE,['unknown'])
    assert len(calls)==1
    pick(148,HERE.parent/'series02',['state'])
    assert len(calls)==2
