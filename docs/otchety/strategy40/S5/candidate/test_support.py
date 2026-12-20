from datetime import timedelta
from dataclasses import replace
from fractions import Fraction as Q

import pytest

from candidate.features import layers, peer_layers, band
from candidate.support import Case,both
from conditional.test_slots import D, A, sample
from conditional.schedule05 import address,index
from r05_adapter import PAPERS


@pytest.mark.parametrize('edge,number',[(25,1),(50,2),(100,3)])
def test_endpoints(edge,number):
    x = Q(edge,10000)
    assert band(x-Q(1,10**18))==band(x)==number
    assert band(x+Q(1,10**18))==number+1
    with pytest.raises(ValueError):
        band(Q(0))


@pytest.mark.parametrize('idea','ABC')
@pytest.mark.parametrize('t',[4,5,9,10])
def test_layers(idea,t):
    bars = sample(t=t)
    data = index(bars)
    bound = address(D,t)
    prefix = index([b for b in reversed(bars) if b.time<=bound])
    if t==4 and idea=='C':
        for fn in (layers,peer_layers):
            with pytest.raises(ValueError):
                fn(data,D,A,t,idea)
        return
    a = layers(data,D,A,t,idea)
    b = peer_layers(prefix,D,A,t,idea)
    assert a==b
    assert a[0]==4 and a[1]==(-1 if idea=='B' else 0)
    if idea=='C':
        assert a[-2:]==(4,4)


def cases(n=20,tickers=5):
    return [Case((D+timedelta(days=i)).isoformat(),p,6,(1,0,0,0),i>=n,.75 if i>=n else -.5)
            for i in range(2*n) for p in PAPERS[:tickers]]


def test_thresholds():
    a=both(cases())
    assert a['status']=='SUPPORTED' and a['weight']==100 and a['contrast']==1.25
    assert both(cases(n=19))['status']=='INSUFFICIENT'
    assert both(cases(tickers=4))['status']=='INSUFFICIENT'
    assert both([])['contrast'] is None
    with pytest.raises(ValueError,match='duplicated'):
        both(cases()*2)


def test_same_sides_no_shared_strata():
    changed = [replace(x,slot=7) if x.allowed else x for x in cases()]
    a = both(changed)
    assert a['raw'][0]==a['raw'][1]==dict(n=100,dates=20,tickers=5)
    assert a['loss']==[1.,1.] and a['status']=='INSUFFICIENT'
    assert a['common']==a['weight']==0 and a['contrast'] is None


def test_nonuniform_weight():
    rows = cases()
    leftovers = [replace(q,money=-2.5) if q.paper==A and not q.allowed else q
                 for q in rows if q.paper!=A or not q.allowed or int(q.date[-2:])%2==0]
    amount = sum(x.paper==A and x.allowed for x in leftovers)
    out = both(leftovers)
    assert out['weight']==80+amount
    assert out['contrast']==(80*1.25+3.25*amount)/(80+amount)
    assert out['matched'][0]['n']==100


@pytest.mark.parametrize('point,expected',[(98,-1),(100,0),(102,1)])
def test_gap(point,expected):
    bars = [replace(b,open=Q(point),high=Q(103)) if b.time==address(D,1) and b.ticker==A else b
            for b in sample()]
    for fn in (layers,peer_layers):
        assert fn(index(bars),D,A,5,'B')[1]==expected


@pytest.mark.parametrize('last',[99,100])
def test_auxiliary_zero(last):
    bars = [replace(b,close=Q(last if b.time==address(D,5) else 100),high=Q(101),low=Q(98),open=Q(100))
            if b.ticker!=A and b.time.date()==D else b for b in sample()]
    for fn in (layers,peer_layers):
        assert fn(index(bars),D,A,5,'CM')[-2:]==(0,0 if last==100 else 3)
        with pytest.raises(ValueError):
            fn(index(bars),D,A,5,'C')


def test_mixed_halves_cannot_fill_distinct_dates():
    from candidate.support import screen, verify
    first = cases(n=10)
    second = [replace(x,date=x.date.replace('2017-','2019-')) for x in first]
    assert both(first)['status']==both(second)['status']=='INSUFFICIENT'
    for fn in (both,screen,verify):
        with pytest.raises(ValueError,match='mixed R1 and R2'):
            fn(first+second)


def test_different_halves_never_make_a_cell():
    first = [x for x in cases() if x.allowed]
    second = [replace(x,date=x.date.replace('2017-','2019-'),allowed=False) for x in first]
    assert first[0].stratum!=second[0].stratum
    assert both(first)['common']==both(second)['common']==0
    with pytest.raises(ValueError,match='mixed R1 and R2'):
        both(first+second)
