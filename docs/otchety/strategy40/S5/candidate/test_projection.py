from datetime import datetime
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction as F
import math
import pytest

from candidate.projection import AT, build, rational, coefficient
from conditional.schedule05 import address, prior, index, signal
from conditional.independent05 import independent
from capital05_panel import panel
from r05_adapter import TRADE, assemble


@pytest.mark.parametrize('point',[.000001, .00999999, .1, 1., 100., 1e5])
@pytest.mark.parametrize('paper',['AFLT','IRAO'])
def test_equal_and_adjacent(point,paper):
    stamps = [datetime(2015,1,19,23,50),AT,datetime(2015,1,20,10)]
    for stamp in stamps:
        divisor = 100 if stamp>=AT and paper=='IRAO' else 1
        values = [math.nextafter(point,0.),point,math.nextafter(point,math.inf)]
        expected = [F(Decimal(str(v)))/divisor for v in values]
        a = [rational(paper,stamp,v) for v in values]
        b = [coefficient(paper,stamp,v) for v in values]
        assert a==b==expected and a[0]<a[1]<a[2]
        for v in values:
            volume = F(Decimal(str(v)))*divisor
            assert rational(paper,stamp,v,True)==volume==coefficient(paper,stamp,v,True)
            assert abs(float(rational(paper,stamp,v))-v/divisor)<=math.ulp(v/divisor)


@pytest.mark.parametrize('bad',[math.nan,-math.inf,math.inf,-1.,0.])
@pytest.mark.parametrize('fn',[rational,coefficient])
def test_bad_value(fn,bad):
    with pytest.raises(ValueError):
        fn('IRAO',AT,bad)
    assert fn('IRAO',AT,0.,True)==0


def test_binary_difference():
    x = .07
    assert float(rational('IRAO',AT,x))!=x/100.
    assert abs(float(coefficient('IRAO',AT,x))-x/100.)==math.ulp(x/100.)


@pytest.fixture(scope='module')
def views():
    return assemble(panel())


def test_boundary(views):
    a,b = [build(views,r) for r in ('author','independent')]
    assert a.report==b.report and a.report['yields']==1
    for d in a.days:
        if d<TRADE.date() or d.weekday()>4:
            continue
        x,y = a.rows(d),b.rows(d)
        assert len(x)==54*17 and x==y
        assert signal(index(a.rows(prior(d))+x),d)==independent(y+b.rows(prior(d)),d,2)


def test_wrong_financial_price(views):
    market,*rest = views
    raw = market['bary']['IRAO'].copy()
    raw.loc[1,'open'] = math.nextafter(raw.loc[1,'open'],math.inf)
    other = dict(market,bary=dict(market['bary'],IRAO=raw))
    with pytest.raises(ValueError,match='basis differs'):
        build((other,*rest),'author')


def test_mismatched_adjustment(views):
    *markets,source = views
    copy = source['normalized_raw'].copy()
    mask = (copy.ticker=='IRAO')&(copy.vremya>=AT)
    copy.loc[mask,'volume'] *= 1.01
    with pytest.raises(ValueError,match='volume'):
        build((*markets,dict(source,normalized_raw=copy)),'independent')

@pytest.mark.parametrize('point',[math.nextafter(.07,0.),.07,math.nextafter(.07,1.)])
def test_local_binary_neighbours(point):
    from conditional.test_slots import D,sample
    rows = sample(t=5,target='IRAO')
    def substitute(b):
        if b.ticker!='IRAO' or b.time.date()!=D:
            return b
        k = 1+int((b.time-address(D,1)).total_seconds()/600)
        raw = point if k==5 else .06
        o = rational('IRAO',AT,raw)
        return replace(b,open=o,high=rational('IRAO',AT,.07 if k!=5 else .08),
                       low=rational('IRAO',AT,.05),close=o)
    tape = list(map(substitute,rows))
    a = signal(index(tape),D)
    b = independent(tape,D,2)
    assert a==b
    assert a['IRAO','AI'].status==('ELIGIBLE' if point>.07 else 'NO_EVENT')
