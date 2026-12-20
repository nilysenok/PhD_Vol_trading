from datetime import date,timedelta
import pytest
import deposit_range as d
from test_deposit_shape import example


def test_window():
    for _,a,b in d.parts():
        r=d.query(a,b)
        assert str(a).encode() in r.data and str(b).encode() in r.data
    for a,b in [(d.FIRST-timedelta(days=1),d.LAST),(d.FIRST,d.LAST+timedelta(days=1)),(d.LAST,d.FIRST)]:
        with pytest.raises(ValueError):
            d.query(a,b)
    with pytest.raises(ValueError):
        d.parse(example(),d.FIRST,date(2018,12,31))


def test_equal_versions():
    group=[]
    for i in range(1,5):
        group.extend(d.parse(example('2019-01-0'+str(i)),d.FIRST,d.LAST))
    assert d.coverage(group,list(group))['terms']['EMPTY']['complete']==0
    with pytest.raises(ValueError):
        d.coverage(group,group[:-1])
    with pytest.raises(ValueError):
        d.coverage(group[:-1],group[:-1])
