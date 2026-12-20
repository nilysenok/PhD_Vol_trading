from itertools import product
import pytest
from peer607 import years as y
from peer607.charges import Compare


def sample():
    months={k+'-02' for k in y.YEARS}|{'2020-05'}
    epochs=y.expected(months)
    ticks=set('ABCDEFGHIJKLMNOPQ')
    d={(p,k,t):{} for p in y.PATHS for k,names in [('period',months),('quarter',epochs),
        ('all',['R']),('part',y.ACTIVE),('t',ticks),('year',y.YEARS)] for t in names}
    return d,*[{(str(i),t,label):dict(p=y.PATHS[i]) for i,t,label in product(range(25),ticks,names)}
               for names in (y.YEARS,epochs)]


def test_grid():
    assert list(map(len,y.grid(*sample())))==[17,8,8]


@pytest.mark.parametrize('which',[0,1,2])
def test_bad(which):
    tables=sample()
    index=tables[which]
    key=list(index)[-1]
    index[(*key[:2],'2030')]=index.pop(key)
    with pytest.raises(AssertionError):
        y.grid(*tables)


def test_wrong_ticker():
    d,a,q=sample()
    next(iter(q.values()))['p']='not a book'
    with pytest.raises(AssertionError):
        y.grid(d,a,q)


def test_quarters():
    months={s+'-12' for s in y.YEARS}
    assert y.expected(months)=={s+'Q4' for s in y.YEARS}
    with pytest.raises(AssertionError):
        y.expected(months|{'2018-13'})


def test_turnover():
    r=dict.fromkeys(y.SLOTS,'0')
    v=dict(r,u='2',fee='0.001',net='-0.001',xs='-0.001')
    y.flow(v,Compare())
    v['u']='1'
    with pytest.raises(AssertionError):
        y.flow(v,Compare())
