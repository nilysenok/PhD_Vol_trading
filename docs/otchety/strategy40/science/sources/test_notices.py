from datetime import date, timedelta

import pytest

import notices as n


def test_chain():
    rows = n.records()
    assert n.summary(rows) == dict(n=56, min_lag=35, max_lag=56, dow={'1':1,'4':1,'5':54}, s2=[30,24])
    assert n.upcoming(rows,date(2015,1,1)) == date(2015,1,30)
    assert n.upcoming(rows,date(2021,12,30)) is None
    for a,b,*_ in rows:
        if a.year>=2015:
            assert n.upcoming(rows,a)==a
            assert n.upcoming(rows,a+timedelta(days=1))==b
        assert n.upcoming(rows,b)==b
    with pytest.raises(ValueError):
        n.upcoming(rows,date(2021,12,31))


def test_future():
    rows = n.records()
    for i,(a,b,*_) in enumerate(rows):
        assert n.upcoming(rows,b)==n.upcoming(rows[:i+1],b)
        assert n.upcoming(rows[:i],b) is None


def test_html():
    a,_,_,phrase = n.records()[0]
    page = f'<p>{phrase}. Время 13:30 мск.</p><p>{a:%d.%m.%Y} 00:00:00</p>'
    assert n.evidence(page.encode(),a,phrase)==n.evidence(page.replace(' ','&nbsp;').encode(),a,phrase)
    for before,after in [('13:30','13:31'),('30 января','31 января'),('00:00:00','13:00:00')]:
        with pytest.raises(ValueError):
            n.evidence(page.replace(before,after).encode(),a,phrase)
