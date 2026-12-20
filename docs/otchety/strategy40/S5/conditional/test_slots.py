"""Contract examples and adversarial prefixes. All prices and dates generated here."""
from datetime import date, timedelta
from dataclasses import replace
from fractions import Fraction as Q
import random

import pytest

from conditional.independent05 import independent, execution
from conditional.schedule05 import address, prior, normalize, signal, index, settle, PAPERS
from peer05_engine import DAY_BOOKS

D = date(2017,4,10)  # arbitrary Monday
F = D-timedelta(days=3)
A,B = PAPERS[:2]


def candle(p,d,k,c=100,lo=None,vol=20):
    factor = 100 if p=='IRAO' else 1
    return normalize(p,address(d,k),c*factor,(c+1)*factor,(c-1 if lo is None else lo)*factor,
                     c*factor,Q(vol,factor),tick=1,price_factor=Q(1,factor))


def sample(t=5,m=4,target=A,until=54):
    records = []
    for p in PAPERS:
        records.extend(candle(p,F,k) for k in range(1,55))
        trigger = t if p==target else m
        records.extend(candle(p,D,k,98 if k==1 else 104 if k>=trigger else 100)
                       for k in range(1,until+1))
    return records


def remove(rows,paper,day,k):
    return [b for b in rows if b.ticker!=paper or b.time!=address(day,k)]


def both(rows,day=D,lag=2):
    bars = index(rows)
    author = signal(bars,day,lag)
    peer = independent(list(reversed(rows)),day,lag)
    assert len(author)==136 and author==peer
    for p in PAPERS:
        for book in DAY_BOOKS:
            decision = author[p,book]
            if decision.status=='ELIGIBLE':
                assert address(day,decision.target)-address(day,decision.k)==timedelta(minutes=lag*10)
    return author


def pair_exit(rows,p,idea,d=D):
    a = settle(index(rows)[p],d,idea)
    b = execution(list(reversed(rows)),p,d,idea)
    assert a==b
    return a


@pytest.mark.parametrize('lag',[2,3])
@pytest.mark.parametrize('t',[4,5,9,10])
def test_edges(t,lag):
    rows = sample(t=t)
    out = both(rows,lag=lag)
    for book in ('AI','BP','B','CM','CQ'):
        d = out[A,book]
        assert (d.probe,d.k,d.target)==(t,t,t+lag)
        assert d.status==('SALE_DEADLINE' if t+lag>=13 else 'ELIGIBLE')
    for book in ('AD','A'):
        d = out[A,book]
        if t==10:
            assert d.status=='EDGE' and not d.target
        else:
            assert d.target==t+lag+1
            assert d.status==('SALE_DEADLINE' if t+1+lag>=13 else 'ELIGIBLE')
    c = out[A,'C']
    assert c.first_market==4 and c.structural==(t==4)
    if t==4:
        assert c.status=='SIMULTANEOUS'
    else:
        assert c.status==out[A,'CQ'].status
    decision = out[A,'AI']
    if t+lag==13:
        assert pair_exit(rows,A,decision)==('SALE_DEADLINE',None,None)
    else:
        assert pair_exit(rows,A,decision)==('CLOSED',address(D,t+lag),address(D,13))


def test_previous_monday_ignores_weekend():
    rows = sample()
    assert prior(D)==F
    noisy = rows+[candle(p,weekend,k,10000) for weekend in (D-timedelta(days=1),D-timedelta(days=2))
                  for p in PAPERS for k in range(1,55)]
    baseline = both(rows)
    assert baseline[A,'B'].status==baseline[A,'C'].status=='ELIGIBLE'
    assert both(noisy)==baseline


def test_holiday_no_skip():
    tuesday = D+timedelta(days=1)
    rows = [replace(b,time=b.time+timedelta(days=1)) if b.time.date()==D else b for b in sample()]
    out = both(rows,tuesday)
    assert all(out[p,'B'].status==out[p,'BP'].status=='MISSING_PREVIOUS' for p in PAPERS)
    assert all(out[p,k].status=='MISSING_MARKET' for p in PAPERS for k in ('CM','CQ','C'))
    assert out[A,'AI'].status=='ELIGIBLE'


def test_hole_previous_component():
    rows = remove(sample(),A,F,54)
    out = both(rows)
    assert out[A,'B'].status==out[A,'BP'].status=='MISSING_PREVIOUS'
    assert out[A,'C'].status=='ELIGIBLE'
    assert all(out[p,'CQ'].status==out[p,'C'].status=='MISSING_MARKET' for p in PAPERS if p!=A)
    assert out[B,'B'].status=='ELIGIBLE'


def test_current_early_close_carry_and_censor():
    brief = sample(until=9)
    first = both(brief)
    d = first[A,'B']
    assert d==both(sample())[A,'B'] and d.status=='ELIGIBLE'
    assert pair_exit(brief,A,d)==('CENSORED',address(D,7),None)
    next_day = D+timedelta(days=1)
    full = brief+[replace(b,time=b.time+timedelta(days=1)) for b in sample() if b.time.date()==D]
    assert pair_exit(full,A,d)==('FORCED_OVERNIGHT',address(D,7),address(next_day,1))
    later = both(full,next_day)
    assert later[A,'C'].status=='MISSING_MARKET' and later[A,'B'].status=='MISSING_PREVIOUS'
    more = brief+[candle(A,D,15,111)]
    assert pair_exit(more,A,d)==('LATE_EXIT',address(D,7),address(D,15))


def test_missing_before_and_after_order():
    rows = sample()
    for k in (1,4,5):
        d = both(remove(rows,A,D,k))
        assert d[A,'B'].status==d[A,'AI'].status=='MISSING_PREFIX'
    before = both(rows)[A,'AI']
    unseen = remove(rows,A,D,6)
    d = both(unseen)
    assert d[A,'A'].status==d[A,'AD'].status=='MISSING_CONFIRMATION'
    assert d[A,'AI']==before and pair_exit(unseen,A,before)[1]==address(D,7)
    hole = remove(rows,A,D,7)
    assert both(hole)[A,'AI']==before and pair_exit(hole,A,before)==('EXPIRED',None,None)
    banned = [replace(b,forbidden=True) if b.ticker==A and b.time==address(D,7) else b for b in rows]
    assert both(banned)[A,'AI']==before and pair_exit(banned,A,before)==('BAN',None,None)


@pytest.mark.parametrize('back',[100,99])
def test_earlier_but_no_current(back):
    rows = [candle(b.ticker,D,5,back) if b.ticker!=A and b.time==address(D,5) else b for b in sample()]
    out = both(rows)
    assert out[A,'C'].first_market==4
    assert out[A,'C'].status==out[A,'CQ'].status=='NO_CURRENT'
    assert out[A,'CM'].status=='ELIGIBLE'


def test_market_prefix_and_future():
    rows = sample()
    first = both(rows)
    no_peer = both(remove(rows,B,D,3))
    assert no_peer[A,'CM'].status=='MISSING_MARKET' and first[A,'AI']==no_peer[A,'AI']
    for mutate in ('price','volume'):
        shocked = []
        for b in rows:
            if b.time>=address(D,6):
                b = (replace(b,high=Q(777),close=Q(777),open=Q(777),low=Q(77)) if mutate=='price'
                     else replace(b,volume=Q(0)))
            shocked.append(b)
        other = both(shocked)
        for key,d in first.items():
            if d.k and d.k<=5:
                assert d==other[key]


def test_volumes_and_normalization():
    x = candle('IRAO',D,4,103)
    assert (x.open,x.high,x.low,x.close,x.volume)==(103,104,102,103,20)
    for kwargs in (dict(tick=0,price_factor=1),dict(tick=1,price_factor=0),
                   dict(tick=7,price_factor=1)):
        with pytest.raises(ValueError):
            normalize(A,address(D,1),100,101,99,100,20,**kwargs)
    rows = sample()
    assert both([replace(b,volume=Q(0)) for b in rows])==both(rows)
    with pytest.raises(ValueError,match='duplicate'):
        index(rows+[rows[0]])
    with pytest.raises(ValueError,match='overlap'):
        index(rows+[replace(rows[0],time=rows[0].time+timedelta(minutes=5))])


def test_shifted_bar_and_lost_price():
    rows = remove(sample(),B,D,4)
    shifted = replace(candle(B,D,4,110),time=address(D,4)+timedelta(minutes=2))
    clean = remove(rows,B,D,5)+[shifted]
    assert both(clean)[A,'C'].status=='MISSING_MARKET'


@pytest.mark.parametrize('seed',range(8))
def test_generated_prefixes(seed):
    rng = random.Random(seed)
    rows = []
    for p in PAPERS:
        for d in (F,D):
            for k in range(1,55):
                if rng.randrange(200)==0:
                    continue
                rows.append(candle(p,d,k,rng.randrange(92,111)))
    rng.shuffle(rows)
    for lag in (2,3):
        both(rows,lag=lag)
