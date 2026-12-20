import pytest
import miacr_retry as c
from fractions import Fraction as Q
from datetime import date


@pytest.mark.parametrize('point,value',[(0,0),(1,100),(Q(1005,1000),101),(-Q(1005,1000),-101),
                                      (Q(1004,1000),100),(Q(1006,1000),101)])
def test_nearest(point,value):
    q=Q(point)
    assert c.rounded(q)==value and c.ties(q)==(abs(q)==Q(1005,1000))


def test_ties():
    x,y,z=range(3)
    v={x:(Q('5.995'),Q(5),Q('6.1')),y:(Q('6.001'),Q(5),Q('6.13')),z:(Q('6.003'),Q(5),Q('6.15'))}
    assert c.same_print(v)==dict(equal=3,distinct=2,days=3)
    assert c.same_print(v,drop=True)==dict(equal=1,distinct=0,days=0)
    assert c.same_print(v,{x:(4,1),y:(5,1)})['equal']==0


def test_print():
    rows={date.fromisoformat(k):tuple(None if x is None else Q(x,100) for x in v)
          for k,v in c.a.PRINTED.items()}
    for rate in ('7.725','7.735','7.73'):
        rows[date(2018,12,29)]=(Q(rate),Q('7.73'),None)
        r=c.printed(rows)
        assert r['blank']==1 and r['exact']+r['ties']==8
    for bad in [(Q('7.72499'),Q('7.73'),None),(Q('7.73'),Q('7.73'),0)]:
        rows[date(2018,12,29)]=bad
        with pytest.raises(ValueError):
            c.printed(rows)
