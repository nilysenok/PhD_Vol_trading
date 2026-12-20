from datetime import date, timedelta
from decimal import Decimal
import pytest
import curve_available as a
from curve_delivery import mapped

DAY=date(2017,9,11)


def build():
    return {DAY+timedelta(days=k):(Decimal(k),)*12 for k in (-1,0,1,3,7)}


def test_mixed():
    next_day=DAY+timedelta(days=1)
    dates=(next_day,DAY+timedelta(days=7))
    view=a.delayed(a.c.history(build()),dates)
    assert view(next_day)==()
    assert len(view(next_day+timedelta(days=1)))==1
    assert len(view(dates[1]))==1
    assert view(dates[1]+timedelta(days=1),True)==()
    result=view(dates[1]+timedelta(days=1))
    assert len(result)==3
    assert list(result)==[row for _,row in mapped(build(),dates,DAY)]


def test_future():
    data=build()
    t=DAY+timedelta(days=2)
    original=a.delayed(a.c.history(data),[t])(t+timedelta(days=2))
    data[t]=(Decimal(888),)*12
    assert a.delayed(a.c.history(data),[t,t+timedelta(days=2)])(t+timedelta(days=2))==original


@pytest.mark.parametrize('bad',[False,1,None])
def test_gate(bad):
    with pytest.raises(ValueError,match='START'):
        a.load(lambda _:bad)


@pytest.mark.parametrize('days',[(),(DAY,),('2019-01-03',),(date(2020,1,1),)*2])
def test_days(days):
    with pytest.raises(ValueError):
        a.delayed(None,days)
