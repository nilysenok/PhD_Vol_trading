"""Protocol checks with fake responses only."""
from datetime import date
import json
from urllib.error import HTTPError

import pytest
import weekly_oil as w


def test_weeks():
    grid = list(w.calendar())
    assert len(grid) == 365 and len(set(a for a,d in grid)) == 365
    assert [len(d) for a,d in grid] == [3]*364+[2]
    assert grid[0][0] == date(2015,1,7) and grid[-1][1][-1] == date(2021,12,30)
    assert len({w.link(day) for a,d in grid for day in d}) == 1094


@pytest.mark.parametrize('day', [date(2014,12,31),date(2021,12,31),date(2021,12,26)])
def test_bad_dates(day):
    with pytest.raises(ValueError):
        w.link(day)


def test_pdf_validation():
    d=date(2016,10,13)
    b=b'%PDF-'+b'1'*1240+b'%%EOF'
    url=w.link(d)
    m='application/pdf'
    assert w.validate(d,url,m,b)==w.digest(b)
    for x,y,z in [(url+'x',m,b),(url,'text/html',b),(url,m,b[:-3]),
                  (url,m,b[2:]),(url,m,b[:6]+b'0'*w.LIMIT+b[-5:])]:
        with pytest.raises(ValueError):
            w.validate(d,x,y,z)


def unavailable(day, status=404):
    raise HTTPError(w.link(day),status,'test',None,None)


def test_missing_delayed(tmp_path):
    grid=list(w.calendar())[:2]
    def delayed(d):
        if d!=grid[1][1][1]:
            unavailable(d)
        return b'test',w.digest(b'test'),None
    with (tmp_path/'journal').open('x') as out:
        r=w.collect(tmp_path,out,grid,delayed,lambda t:None)
    assert r == dict(counts={3:1},missing=['2015-01-07'],files=1)
    logs=[json.loads(line) for line in (tmp_path/'journal').read_text().splitlines()]
    assert logs[-1]['day']=='2015-01-15' and logs[-1]['modified'] is None


@pytest.mark.parametrize('kind', ['repeated','unavailable','forbidden'])
def test_stop(tmp_path,kind):
    def bad(day):
        if kind=='repeated':
            return b'test',w.digest(b'test'),None
        unavailable(day,403 if kind=='forbidden' else 503)
    with (tmp_path/'journal').open('x') as out:
        with pytest.raises(HTTPError if kind=='forbidden' else ValueError):
            w.collect(tmp_path,out,list(w.calendar())[:3],bad,lambda t:None)
    if kind=='forbidden':
        assert len((tmp_path/'journal').read_text().splitlines())==1
