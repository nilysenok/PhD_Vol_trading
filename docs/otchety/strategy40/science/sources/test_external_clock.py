from datetime import date, datetime, timedelta
from decimal import Decimal as D
from hashlib import sha256
import pytest

import external_clock as e

M=date(2017,1,30)
def days(n):
    return M+timedelta(days=n)


def test_next_day_only():
    rows=[(M,D(1)),(days(1),D(2)),(days(4),D(7))]
    v=e.levels(rows)
    assert v(M,n=1)==() and v(days(1))==()
    assert v(days(2))==v(days(4))==tuple(rows[:2])
    assert v(days(5))==tuple(rows[1:])
    rows[2]=(days(4),D(7777))
    assert e.levels(rows)(days(4))==v(days(4))


def test_calendar_past_only():
    records=[(M,days(3)),(days(3),days(11))]
    at=e.events(records)
    assert at(M)==() and at(days(3))==(records[0],)
    assert at(days(4))==tuple(records)
    late=e.events(records,lag=2)
    assert late(days(1))==() and late(days(4))==(records[0],)
    assert late(days(5))==tuple(records)


def test_bank_missing_whole_window():
    v=e.levels([(days(i),D(11),D(3)) for i in [0,1,2,3,4,5,7,8]],bank=True)
    assert v(days(2)) and not v(days(2),extra=True)
    assert not v(days(3),1) and not v(days(4)) and v(days(5))
    assert not v(days(5),3)
    assert not v(days(6),1) and not v(days(8)) and v(days(9))


@pytest.mark.parametrize('bad',[False,None,1,datetime(2019,10,1),e.FIRST-timedelta(1),e.LAST+timedelta(1)])
def test_bad_dates(bad):
    for view in (e.levels([(M,D(5))]),e.events([(M,days(3))])):
        with pytest.raises(ValueError):
            view(bad)


@pytest.mark.parametrize('bad',[[[M,D(3)],[M,D(2)]],[[days(1),D(3)],[M,D(2)]],
                                [[M,D('nan')]],[[M,D(-1)]],[[M,7]]])
def test_bad_prices(bad):
    with pytest.raises(ValueError):
        e.levels(bad)


def test_unstarted(tmp_path,monkeypatch):
    monkeypatch.setattr(e,'HERE',tmp_path)
    for name in e.FAMILIES:
        with pytest.raises(ValueError,match='active START'):
            e.load(name,lambda spec:1)
    with pytest.raises(ValueError,match='family'):
        e.load('other',None)


def test_terminated(tmp_path,monkeypatch):
    monkeypatch.setattr(e,'HERE',tmp_path)
    monkeypatch.setattr(e,'decode',lambda *args:None)
    pin=sha256(b'fixture').hexdigest()
    monkeypatch.setitem(e.PINS,'cbr',{'test.csv':pin})
    manifest=e.spec('cbr')
    manifest.clear()
    assert e.spec('cbr')
    test=tmp_path/'test.csv'
    test.write_bytes(b'other')
    with pytest.raises(ValueError,match='test.csv'):
        e.load('cbr',lambda spec:True)
    test.write_bytes(b'fixture')
    live=iter([True,False])
    with pytest.raises(ValueError,match='closed'):
        e.load('cbr',lambda spec:next(live))
