"""Artificial sessions, exact comparisons and counterfactual prefix changes."""
from datetime import date, timedelta
from fractions import Fraction as Q
import math
import random

import pandas as pd
import pytest

from conditional.schedule05 import Bar, address, prior
from r05_adapter import PAPERS
from s502 import author, peer
from s502.schema import DAY, index_closes, issuance, price_above, votes

D = date(2018,6,4)
P = PAPERS[0]


def session(t=4,c=104,m=None,before=range(9),now=range(9),day=D,old=(99,101)):
    rows=[]
    for i,p in enumerate(PAPERS):
        for j in range(1,11):
            value=Q(100)
            if p==P and j>=t:
                value=Q(str(c))
            if p!=P and (j==t-1 and i-1 in before or j==t and i-1 in now):
                value=Q(99)
            high=max(Q(101),value)
            rows.append(Bar(p,address(day,j),value,high,value,value,Q(1)))
    prior_ix={i:Q(str(v)) for i,v in enumerate(old,1)}
    if m is None:
        m=[100]*(t-1)+[102]
    today={i:Q(str(v)) for i,v in enumerate(m,1)}
    return rows,day,{prior(day):prior_ix,day:today}


def check(rows,d,ix,lag=2):
    a=author.scan(rows,d,ix,lag)
    b=peer.scan(rows[::-1],d,ix,lag)
    assert a==b
    assert set(a)==set(PAPERS)
    for p,r in a.items():
        assert set(r.decisions)==set(DAY)
        f=r.facts
        if f.now>=0:
            assert f.before>=0 and 0<=f.now<=65535 and f.before<=65535
            assert votes(f.now)==votes(f.before)+f.joined-f.left
            assert max(0,votes(f.before)+votes(f.now)-16)<=f.common<=min(votes(f.before),votes(f.now))
    return a[P]


@pytest.mark.parametrize('t',[4,5,9,10])
@pytest.mark.parametrize('lag',[2,3])
def test_absolute(t,lag):
    r=check(*session(t=t),lag)
    state='ELIGIBLE' if t+lag<=12 else 'SALE_DEADLINE'
    assert r.facts.t==t and r.facts.can_fail and r.facts.can_pass
    for name in ('P','AQ','A','CK','CW','C'):
        e=r.decisions[name]
        assert (e.status,e.target)==(state,t+lag)
        assert issuance(D,r)[name]==address(D,t+1)


@pytest.mark.parametrize('z',[100.5,math.nextafter(101,0.),101.,math.nextafter(101,math.inf),102.])
def test_exact_event_threshold(z):
    r=check(*session(m=[100,100,100,z]))
    assert r.facts.automatic==(z<=101.)
    assert r.facts.can_fail==(z>101.)
    assert r.facts.can_pass and r.decisions['A'].status=='ELIGIBLE'


@pytest.mark.parametrize('delta',[-1,0,1])
def test_strict_at_level(delta):
    c=102. if delta==0 else math.nextafter(102.,math.inf if delta>0 else 0.)
    r=check(*session(c=c))
    assert r.decisions['AQ'].status=='ELIGIBLE'
    assert r.decisions['A'].status==('ELIGIBLE' if delta>0 else 'NO_RELATIVE')


@pytest.mark.parametrize('scale',[1,100])
def test_real_interval_unreachable(scale):
    u=Q(101,scale)
    high=price_above(u,scale)
    assert high>u
    assert peer.reachable(u,(high+u)/2,scale)==(False,True)
    assert peer.reachable(u,high,scale)==(True,True)
    assert peer.reachable(u,Q(10)**400,scale)==(True,False)
    assert price_above(Q(10)**400,scale) is None


def test_unreachable_in_snapshot():
    # 101*100/100, with a threshold inside the gap to the adjacent representable decimal.
    rows,d,ix=session(m=[100,100,100,101])
    ix[d][4]+=Q(1,10**18)
    r=check(rows,d,ix)
    assert not r.facts.automatic and not r.facts.can_fail and r.facts.can_pass


def test_previously_above():
    r=check(*session(t=5,m=[100,100,100,99,102]))
    assert r.decisions['P'].status=='ELIGIBLE'
    assert r.decisions['A'].status==r.decisions['AQ'].status=='ALREADY_ABOVE'


@pytest.mark.parametrize('m,reason', [
    ([100,100,101,102],'ELIGIBLE'),([100,99,101,102],'ELIGIBLE'),
    ([100,98,101,102],'BELOW_RANGE'),([101,101,101,102],'ALWAYS_HIGH'),
    ([100,101,100,101],'NOT_UPPER'),([100,101,101,100],'NOT_UPPER')])
def test_b_market_transition(m,reason):
    r=check(*session(m=m))
    assert r.decisions['BK'].status=='ELIGIBLE' and r.decisions['B'].status==reason
    assert (r.decisions['BU'].status=='ELIGIBLE')==(reason!='NOT_UPPER')
    assert r.facts.previous_n==2 and r.facts.previous_first==1 and r.facts.previous_last==2


@pytest.mark.parametrize('history',[(),(100,),(100,100)])
def test_b_no_prior_range(history):
    rows,d,ix=session(old=history)
    assert prior(d)==date(2018,6,1)
    ix[d-timedelta(days=4)]={1:Q(90),54:Q(110)}
    r=check(rows,d,ix)
    assert r.decisions['BK'].status==r.decisions['B'].status=='NO_RANGE'
    assert r.decisions['A'].status=='ELIGIBLE' and r.decisions['C'].status=='ELIGIBLE'


@pytest.mark.parametrize('k',range(8))
def test_voice_rotation(k):
    r=check(*session(now=range(k,9+k)))
    assert r.decisions['C'].status=='ELIGIBLE'
    assert r.facts.common==9-k and r.facts.joined==r.facts.left==k


@pytest.mark.parametrize('n,m,flag',[(8,9,'NEW_WEAK'), (9,8,'NOT_WEAK'),(9,9,'ELIGIBLE'),
                                     (16,16,'ELIGIBLE'),(0,0,'NOT_WEAK')])
def test_vote_threshold(n,m,flag):
    r=check(*session(before=range(n),now=range(m)))
    assert r.decisions['C'].status==flag
    assert r.facts.width==(int(m>12) if m>=9 else -1)


@pytest.mark.parametrize('k',[1,2,3,4,5])
def test_missing_peer_slot(k):
    rows,d,ix=session()
    rows=[b for b in rows if not(b.ticker==PAPERS[-1] and b.time==address(d,k))]
    r=check(rows,d,ix)
    assert r.facts.missing_votes==int(k in (1,3,4))
    assert (r.decisions['CK'].status=='MISSING_BASKET')==(k in (1,3,4))
    assert r.decisions['AQ'].status=='ELIGIBLE'


def test_prefix_and_no_retry():
    rows,d,ix=session(m=[100,100,100,103,103])
    a=check(rows,d,ix)
    cut=[b for b in rows if b.time<=address(d,4)]
    ix[d].pop(5)
    assert a==check(cut,d,ix)
    ix[d].pop(1)
    r=check(rows,d,ix)
    assert r.decisions['P'].status=='ELIGIBLE'
    assert all(r.decisions[k].status=='MISSING_INDEX' for k in DAY[1:])
    assert check([b for b in rows if b.time!=address(d,3)],d,ix).decisions['P'].status=='MISSING_PREFIX'


@pytest.mark.parametrize('x,y',[(25,1),(50,2),(100,3),(-25,-1),(-50,-2),(-100,-3),(0,0)])
def test_band(x,y):
    for delta in (-1,0,1):
        gap=Q(x,10000)+Q(delta,10**15)
        assert author.bucket(gap)==peer.band(1+gap,Q(1))
        if not delta:
            assert author.bucket(gap)==y


def test_random_exact_coverage():
    rng=random.Random(31416)
    for _ in range(85):
        t=rng.randint(4,10)
        before=rng.sample(range(16),rng.randrange(17))
        now=rng.sample(range(16),rng.randrange(17))
        observations=[rng.randrange(96,106) for _ in range(t)]
        rows,d,ix=session(t=t,c=rng.randrange(102,110),m=observations,before=before,now=now)
        rng.shuffle(rows)
        check(rows,d,ix)
        check(rows[1:],d,ix)


def series(stamps,prices):
    x=pd.Series(prices,index=pd.DatetimeIndex(stamps),dtype='float64',name='close')
    return None,None,None,{'index_bars':x,'index_days':x.groupby(x.index.normalize()).last()}


@pytest.mark.parametrize('role',['author','independent'])
def test_clock(role):
    v=series(['2014-01-01 10:00','2018-06-04 10:01','2021-12-30 18:50'],[100,101,102])
    positions,count=index_closes(v,role)
    assert count==1 and positions=={date(2014,1,1):{1:Q(100)},date(2021,12,30):{54:Q(102)}}


@pytest.mark.parametrize('start,end',[('2013-12-31 16:00','2014-01-01 10:00'),
    ('2018-06-04 10:00','2018-06-04 10:00'),('2018-06-04 10:00','2018-06-04 10:09'),
    ('2018-06-04 10:00','2021-12-31 10:00')])
def test_invalid_market_clock(start,end):
    v=series([start,end],[100,101])
    for role in ('author','independent'):
        with pytest.raises(ValueError):
            index_closes(v,role)
