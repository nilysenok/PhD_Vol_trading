from decimal import Decimal as D
import pytest
from deposit_limit import direction,summary,size


@pytest.mark.parametrize('x,label',[('99.4499','below'),('99.45','unresolved'),('100','unresolved'),
                                    ('100.55','unresolved'),('100.5501','above')])
def test_limits(x,label):
    assert direction(D(x),D(100))==label


def test_bad_limit():
    for value in ('0','NaN','-1','Infinity'):
        with pytest.raises(ValueError):
            direction(D(100),D(value))


def test_size():
    assert size(0,1,1) is None
    assert 2.48<size(2,2,1)<2.49
    assert size(2,2,100)>size(2,2,1)>size(20,20,1)
    assert size(10,30,1)==size(30,10,1)


def test_separate():
    r=summary([('above','equal',False),('below','equal',True),('unresolved','discount',True)])
    assert r['n']==3 and r['mixed']==2 and r['target'][1]==size(1,1,1)
