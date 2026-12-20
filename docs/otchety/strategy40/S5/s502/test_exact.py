from dataclasses import replace
from fractions import Fraction as Q
import math
import random

import pytest

from candidate.support import Case
from capital05_money import WEIGHT
from s502 import exact


def points(p,yes,no,slot=4):
    return [Case('2018-03-%02d'%(j+1),p,slot,(2,-1),j>=len(no),float(x))
            for j,x in enumerate(no+yes)]


def result(data):
    q=exact.matched(data)
    if q['weight']==0:
        assert q['ratio'] is q['sign'] is q['contrast'] is None
        return None
    n,d=map(int,q['ratio'])
    assert d>0 and math.gcd(n,d)==1
    assert (n>0)-(n<0)==q['sign']
    assert float(Q(n,d))==q['contrast']
    return Q(n,d)


@pytest.mark.parametrize('up',[math.inf,-math.inf])
@pytest.mark.parametrize('val',[1.,1.e-9,-.005])
def test_one_step_and_opposite_groups(up,val):
    other=math.nextafter(val,up)
    data=points('AFLT',[val,other],[val,val])
    expected=(Q(other)-Q(val))/(2*Q(WEIGHT))
    assert result(data)==expected
    assert result([replace(q,allowed=not q.allowed) for q in data])==-expected
    assert exact.matched(data)['sign']==(1 if up==math.inf else -1)


def test_tie():
    data=points('SBER',[3.,2.,1.],[2.])
    assert result(data)==0 and exact.matched(data)['ratio']==['0','1']


def test_weights_and_row_order():
    first=points('ALRS',[.2,.2],[0.,0.,0.])
    second=points('SBER',[.1,.1,.1],[.5])
    unpaired=points('AFLT',[.5],[])
    data=first+second+unpaired
    rng=random.Random(220)
    for _ in range(10):
        rng.shuffle(data)
        assert result(data)==(2*Q(.2)+Q(.1)-Q(.5))/(3*Q(WEIGHT))
        assert exact.matched(data)['weight']==3
    # Exchange the weights of the two strata, retaining each side's original mean.
    other=points('SBER',[.1,.1],[.5,.5,.5])+points('ALRS',[.2,.2,.2],[0.])
    assert result(other)==(Q(.2)+2*(Q(.1)-Q(.5)))/(3*Q(WEIGHT))


def test_unpaired():
    assert result([]) is None
    assert result(points('SBER',[],[.2])) is None


def test_bad_checker(monkeypatch):
    monkeypatch.setattr(exact,'integer_gap',lambda _: (0,1))
    with pytest.raises(ValueError,match='exact contrast'):
        result(points('AFLT',[.1],[.2]))


def test_disallowed_underflow():
    with pytest.raises(ValueError,match='lost displayed sign'):
        result(points('SBER',[math.ulp(0.),0.,0.],[0.]))


@pytest.mark.parametrize('bad',[1,True,math.nan,math.inf])
def test_only_actual_floats(bad):
    data=points('AFLT',[.1],[.2])
    with pytest.raises(ValueError,match='binary64'):
        result([data[0],replace(data[1],money=bad)])
