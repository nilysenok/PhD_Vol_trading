from datetime import datetime
from fractions import Fraction

import pytest

from audit_s605 import durations
from audit_s605_weights import compare


def fixture():
    # One unmatched stock on the left. The two retained cells have different sizes.
    cells=[('a',1,[[1,3],[2]]),('b',2,[[2,2],[1,1]]),('c',1,[[5],[]])]
    data=[(t,d,band,i,Fraction(value)) for t,band,values in cells
          for i,leg in enumerate(values) for d,value in enumerate(leg)]
    totals=dict(inventory=[['a',1,2,1,1],['b',2,2,2,2]],weight=3,cells=2,
                left=dict(papers=2,buys=4,dates=2,enough=False),
                right=dict(papers=2,buys=3,dates=2,enough=False),
                all_left=dict(papers=3,buys=5,dates=2),all_right=dict(papers=2,buys=3,dates=2),
                m1=20000.,m2=40000/3,D=20000/3,sign=1)
    return data,totals


@pytest.mark.parametrize('bad',['weight','cells','sign','m1','D','left','all_right'])
def test_s605_denominators(bad):
    data,totals=fixture()
    compare(data,totals)
    totals[bad]=None
    with pytest.raises(ValueError):
        compare(data,totals)


def test_s605_zero_or_empty():
    data,totals=fixture()
    data=[(*row[:-1],Fraction(0)) for row in data]
    compare(data,dict(totals,m1=0,m2=0,D=0,sign=0))
    zero=dict(buys=0,dates=0,papers=0)
    empty=dict(inventory=[],weight=0,cells=0,all_left=zero,all_right=zero,
               left=dict(zero,enough=False),right=dict(zero,enough=False),
               m1=None,m2=None,D=None,sign=None)
    compare([],empty)
    with pytest.raises(ValueError,match='empty'):
        compare([],dict(empty,sign=0))


def test_s605_sixth_day_and_late_clock():
    from audit_s605 import KEYS
    entry=datetime(2018,2,16,18,20)
    sixth=datetime(2018,2,26,10)
    exit_time=sixth.replace(minute=10)
    r=dict(path='A',ticker='AFLT',entry=entry,stop=exit_time,sixth=sixth,
           days=6,marked=False,over6=False,delayed=True)
    fills={('A','AFLT',entry):exit_time}
    result=dict(long=dict.fromkeys(KEYS[1:],0))
    durations([r],fills,result)
    with pytest.raises(ValueError,match='weekday'):
        durations([dict(r,over6=True)],fills,result)
    with pytest.raises(ValueError,match='weekday'):
        durations([dict(r,delayed=False)],fills,result)
