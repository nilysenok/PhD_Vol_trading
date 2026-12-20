import pytest
from audit_s607 import amount


def test_nonempty():
    r=dict(sums=['1/4','1/2'],D=-1250.,sign=-1,m1=1250.,m2=2500.)
    assert amount(r,2)==(.25,.5)
    for k in r:
        with pytest.raises(ValueError):
            amount(dict(r,**{k:['1/5','1/4'] if k=='sums' else 0}),2)


def test_empty():
    r=dict(sums=['0','0'],D=None,sign=None,m1=None,m2=None)
    assert amount(r,0)==(0,0)
    for k in r:
        with pytest.raises(ValueError):
            amount(dict(r,**{k:['0','1/4'] if k=='sums' else 0}),0)
