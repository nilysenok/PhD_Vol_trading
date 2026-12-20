from datetime import date, timedelta
from decimal import Decimal
import pytest

from bank import parse, valid, FIRST, LAST, link

EXAMPLE=b'<Ostat FromDate="20150101" ToDate="20211230" name="test"><Record Date="02.01.2015"><InRussia>321,4</InRussia><InMoscow>23</InMoscow></Record></Ostat>'


def test_shape():
    assert parse(EXAMPLE,FIRST,LAST)==[(date(2015,1,2),Decimal('321.4'),Decimal('23'))]


@pytest.mark.parametrize('bad',[('321,4','22'),('321,4','nan'),('23<','-1<'),('02.01.2015','31.12.2014'),
                               ('02.01.2015','31.12.2021'),('20150101','20141231'),('20211230','20211231'),
                               ('Ostat','NotOstat'),('InMoscow','InRussia'),('Date="02','Other="02')])
def test_bad(bad):
    with pytest.raises(ValueError):
        parse(EXAMPLE.replace(*(x.encode() for x in bad)),FIRST,LAST)


def test_date_boundaries():
    for a,b in [(FIRST-timedelta(1),LAST),(FIRST,LAST+timedelta(1)),(LAST,FIRST)]:
        with pytest.raises(ValueError):
            link(a,b)
    assert link(FIRST,LAST).endswith('=01/01/2015&date_req2=30/12/2021')


def test_dependencies():
    days=[(date(2017,m,d),) for m,d in [(1,30),(1,31),(2,1),(2,2),(2,3),(3,2),(3,3),(3,6)]]
    assert list(valid(days,2))==[0,1,0,0,1,1,1,1]
    assert list(valid(days,2,True))==[0,0,0,0,1,0,0,1]
    assert list(valid(days,3))==[0,0,0,0,0,1,1,1]
    assert list(valid(days,1))==[1,1,0,1,1,1,1,1]
