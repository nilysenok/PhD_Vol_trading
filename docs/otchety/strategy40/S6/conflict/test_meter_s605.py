"""Readings supplied from memory only, without invoking publication or setup."""
import pytest
from source_s605 import require
from meter_s605 import Meter,summarize,pack


def test_steps():
    b=Meter.__new__(Meter)
    b.initial=b.last=2**40
    b.observed=0
    b.steps=[]
    values=(0,128,-1024,64,0,512,1024,-512,64)
    for i,value in enumerate(values):
        b.index=i//3
        b.meter=lambda:b.last-value
        b._measure()
    out=b.trace()
    assert out["count"]==9 and out["increases"]==1536 and b.observed==1792
    assert b.last==b.initial-256 and out["largest"][0]["probe"]==6
    assert out["largest"][0]["step"]==2 and out["largest"][0]["observed"]==1728


@pytest.mark.parametrize("tot,last",[(64,0),(65,36),(63,36)])
def test_bad_trace(tot,last):
    with pytest.raises(ValueError):
        summarize(pack([(0,64)]),100,tot,last)
