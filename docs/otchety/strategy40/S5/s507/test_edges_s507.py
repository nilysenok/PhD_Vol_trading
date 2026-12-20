"""Calendar gaps, strict crossings and fresh publication controls."""
from datetime import date,timedelta
from fractions import Fraction as Q
from itertools import product
import math
import pytest

from s506.test_calendar_s506 import change
from s507.author import trace
from s507.peer import classify
from s507.examples import bars,stamp
from s507.test_calendar_s507 import D,D2,P,event,run
from s507.coverage import memberships


def test_all_ternary_paths():
    h=Q(100)
    for op in (99,100,101):
        for prices in product((99,100,101),repeat=6):
            args=((op,op),(),prices,(98,)*6,(102,)*6)
            a=trace(h,*args)
            b,s,_=classify((h,)*9,*args,(None,)*3)
            assert all(t==a for t in b)
            j=next((k for k,x in enumerate(prices,1) if x>100),0)
            q=bool(op<=100 and j and j<6 and prices[j]>100 and prices[5]>100)
            assert a.q==q and ('Q' in s)==q and a.j==j
            assert ('AJ' in s)==(op<=100 and 1<=j<=5)
            assert ('C' in s)==q and ('C2' in s)==q and not set(s)&{'B','B2','BY','BR'}
            assert a.repeated==sum(prices[i]>h>=prices[i-1] for i in range(1,6)
                                   if any(k>h for k in prices[:i]))
            assert a.last_run==next((i for i,x in enumerate(reversed(prices)) if x<=h),6)


def altered(n,prices,extra=()):
    edits=[(stamp(D,k),dict(open=prices[k-2] if k>1 else 97,low=96,high=106,close=x))
           for k,x in enumerate(prices,1)]
    return event(n,edits=edits+list(extra))


@pytest.mark.parametrize('prices,pair',[
    ((101,99,99,103,103,103),(True,False)),
    ((101,103,101,103,103,103),(False,True)),
    ((99,99,99,103,103,103),(True,True)),
    ((99,99,99,101,101,102),(False,False)),
    ((99,99,99,99,99,99),(False,False))])
def test_conditional_nesting(prices,pair):
    s=altered(1,prices,[(stamp(D-timedelta(days=2),20),dict(high=102))])
    assert (('A2' in s.flags),('C2' in s.flags))==pair


def test_same_week_different_prior():
    moved=stamp(D-timedelta(days=7),20)
    a=event(2,edits=[(moved,dict(high=104))])
    b=altered(2,[102,99,99,105,105,105],[(moved,dict(high=104))])
    assert a.f.levels==b.f.levels
    assert ('AR' in a.flags,'A2' in a.flags)==(False,True)
    assert ('AR' in b.flags,'A2' in b.flags)==(True,False)
    earlier=stamp(D-timedelta(days=9),20)
    c=event(7,edits=[(earlier,dict(low=97)),(moved,dict(low=94))])
    assert c.f.level('T')==99 and c.f.level('TR')==Q('99.25')
    assert c.f.windows[0].prices.lo0==c.f.windows[2].prices.lo0
    assert ('BR' in c.flags,'B2' in c.flags)==(True,False)


def test_return_layer():
    q=altered(7,(99,101,101,101,101,101))
    assert q.f.visit('U').j==2 and {'Q','BY'}<=set(q.flags) and 'B' not in q.flags
    assert 'B_T' not in {k for k,*_ in memberships(q)}
    assert 'B' not in altered(7,(99.5,98,99.5,103,103,103)).flags
    a=altered(7,(99,99.5,99,103,103,103))
    assert 'B' in a.flags and ('B_H','B',4,0,0) in memberships(a)
    for s in (event(17),):
        assert 'C' in s.flags and 'C_Q' not in {k for k,*_ in memberships(s)}


def test_missing_week_and_month():
    rows=list(bars(7))
    cur=[r for r in rows if r[0].year==2015]
    assert run({P:cur}).f.missing&128
    prior=run({P:[r for r in rows if not 5<= (D-r[0].date()).days <=9]})
    assert prior.f.missing&64 and not prior.flags
    isolated=run({P:[r for r in rows if r[0].year==2015 or r[0].day==1]})
    assert isolated.f.windows[1].cores==(47,) and isolated.f.level('MR')==isolated.f.level('U')
    assert ('CR' in isolated.flags)==('Q' in isolated.flags)
    today=date(2015,1,7)
    extended=rows+[(stamp(d,1),97,97,97,97,1)
                   for d in (date(2014,12,29),date(2014,12,30),date(2014,12,31))]
    s=run({P:extended},today)
    assert s.f.windows[0].dates[0]==date(2014,12,29) and s.f.windows[0].dates[-1]==date(2015,1,2)
    assert not s.f.complete and s.f.missing==32


def test_extra_full_only_and_equal_high():
    old=D-timedelta(days=9)
    rows=list(bars(7))
    tied=[(stamp(old,51),99,104,97,99,1)]
    q=event(extra=tied)
    x=q.f.windows[0].prices
    assert x.hi0<x.hi1 and x.high==104 and x.hi1==q.f.windows[2].prices.hi0
    data={P:[r for r in rows if r[0].date()!=old]+tied,'MTSS':rows}
    assert run(data).f.missing&256
    assert run(data,p='MTSS')==run({'MTSS':rows},p='MTSS')


def test_share_action_both_sides():
    p='IRAO'
    for d in (D,D2):
        for low in (math.nextafter(99.,0.),99.,math.nextafter(99.,math.inf)):
            data=change(list(bars(7)),stamp(d,2),close=low,low=98,high=101)
            data=change(data,stamp(d,3),close=99,low=98,high=101)
            s=run({p:data},d,p)
            factor=1 if d==D else 100
            price=Q(str(float(low*factor)))/factor
            assert s.f.closes[1]==price and ('B' in s.flags)==(price>99)
