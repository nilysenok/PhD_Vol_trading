from dataclasses import replace
from fractions import Fraction
import math
import pytest
from s504.prefix import Campaign,compare


def sample(money=.0007,previous=0.):
    return Campaign((1,),b'x',previous,(previous+money)-previous,Fraction(money))


def test_changed_preceding():
    x,y=sample(),sample(previous=1.)
    assert x.result!=y.result
    assert compare({0:x},{0:y},True)['changed']==1
    assert compare({0:x},{0:x},True)['changed']==0


def test_reject():
    x=sample()
    for changed in [replace(x,components=b'z'),replace(x,static=(2,)),
                    replace(x,result=math.nextafter(x.result,0.)),replace(x,result=-x.result),
                    replace(x,exact=Fraction(0))]:
        with pytest.raises(ValueError):
            compare({0:x},{0:changed})
    with pytest.raises(ValueError):
        compare({0:x},{},True)
    with pytest.raises(ValueError,match='sign'):
        compare({0:sample(1e-17)},{0:sample(1e-17,1.)})
