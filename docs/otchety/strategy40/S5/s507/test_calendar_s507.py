"""Module-level, invented input arrays. No C118 invocation."""
from dataclasses import replace
from datetime import datetime,time,timedelta
from fractions import Fraction as Q
import math
import pytest

from s506.test_calendar_s506 import panel,change
from s506.schema import Feed
from s507 import author,peer
from s507.schema import verify,BAN
from s507.examples import bars,stamp,dates,OUTSIDE

D,D2=dates(2015,1)
P='AFLT'


def run(data,d=D,p=P,ban=(),both=False):
    results=[]
    for role,code in [('author',author),('independent',peer)]:
        raw=panel(data,role,ban)
        [(day,ticker,s,t)]=code.scan(Feed(raw),d,d,(p,))
        assert (day,ticker)==(d,p)
        verify(s)
        verify(t)
        results.append((s,t))
    assert results[0]==results[1]
    return results[0] if both else results[0][0]


def event(n=7,d=D,p=P,blocked=(),extra=(),skips=(),edits=(),outside=None,**kwargs):
    rows=list(bars(n,extra=outside))
    for ts,vals in edits:
        rows=change(rows,ts,**vals)
    return run({p:[r for r in rows if r[0] not in skips]+list(extra)},d,p,blocked,**kwargs)


@pytest.mark.parametrize('day',[D,D2])
@pytest.mark.parametrize('n',range(1,18))
def test_grid(n,day):
    s=event(n,day)
    f=s.f
    assert f.complete and not f.missing and tuple(map(lambda w:len(w.dates),f.windows))==(5,20,5,20)
    assert f.opening==(97,97) and f.prefix==63 and not f.early and not f.pre
    assert f.level('U')==100 and f.level('P')==f.prior[0].close
    assert ('BR' in s.flags)==('B2' in s.flags)
    if n<=6:
        code=''.join('+' if k in s.flags else '.' for k in ('AJ','A','Q','AR','A2'))
        assert code==('++...','..+++','++...','+.+++','+.+++','+.+++')[n-1]
    elif n<=12:
        code=''.join('+' if k in s.flags else '.' for k in ('BY','B','BR','B2'))
        assert code==('++..','+.++','++..','....','+...','....')[n-7]
    else:
        code=''.join('+' if k in s.flags else '.' for k in ('C','CR','C2'))
        expected=(' +.. .++ +++ .++ +++ ' if day==D else ' +.. .++ +.+ ..+ +.+ ')
        assert code==expected.split()[n-13]
        if n==14:
            assert f.level('MR')==(102 if day==D else 103)


@pytest.mark.parametrize('i',range(7))
def test_independent_pivots(i):
    s=event(OUTSIDE[i][0],outside=i)
    assert s.f.visit('U').j==4
    assert s.f.level('TR')==(Q('99.25') if i<5 else Q('99.5') if i==5 else Q(299,3))
    assert ('BR' in s.flags,'B2' in s.flags)==((1,0),(0,1),(1,0),(1,1),(0,0),(0,1),(0,1))[i]


@pytest.mark.parametrize('k',range(1,7))
def test_prefix(k):
    s=event(skips=(stamp(D,k),))
    assert s.f.missing&1024 and not s.flags
    q=event(edits=[(stamp(D,k),dict(volume=0))])
    assert q.f.zero==1<<(k-1) and q.decisions==event().decisions


def test_future():
    q=event()
    assert q==event(skips=[stamp(D,k) for k in range(7,48)])
    assert q==event(edits=[(stamp(D,7),dict(high=150,low=3,close=133)),
                            (stamp(D,8),dict(low=1,high=222,close=2,volume=0))])
    assert q==event(blocked=[stamp(D,8)])
    s=event(blocked=[stamp(D,6)])
    assert s.flags==q.flags and s.f.missing==BAN and not s.decisions
    s=event(extra=[(stamp(D,0),97,101,97,101,1)])
    assert s.flags==q.flags and s.f.early and s.f.pre==(101,) and s.f.visit('U').earlier==(1,)


def test_partial_past():
    a=D-timedelta(days=8)
    q=event(skips=[stamp(a,2)])
    assert not q.f.missing and not q.f.complete
    q=run({P:[r for r in bars(7) if r[0].date()!=a],'IRAO':list(bars(1))})
    assert q.f.missing&256
    other=event(skips=[stamp(a,k) for k in range(1,48)])
    assert len(other.f.windows[0].dates)==4 and other.f.complete
    for i in [1,2]:
        assert event(skips=[stamp(D-timedelta(days=i),47)]).f.missing&(4<<i)


def test_previous_own_weekend_and_extras():
    monday=D-timedelta(days=2)
    sunday=monday-timedelta(days=1)
    q=event(d=monday,extra=[(stamp(sunday,1),90,90,90,90,1)])
    assert q.f.own[0]==sunday and q.f.previous[0]!=sunday and q.f.missing&2
    q=event(extra=[(stamp(D-timedelta(days=1),51),99,105,99,102,1)])
    assert q.f.level('U')==q.f.level('WR')==105 and q.f.level('P')==102


def test_refresh():
    monday=D-timedelta(days=2)
    q=event(d=monday)
    a,b=q.f.windows[0],q.f.windows[2]
    assert a==b and q.f.old[0][0] is not None and q.f.old[2][0] is None
    assert event().f.old==((None,None),)*3
    assert event(d=D2,p='IRAO').flags==event(d=D2).flags


def test_threshold_and_corruption():
    k=stamp(D,2)
    for value,truth in [(99,False),(math.nextafter(99.,math.inf),True),
                        (math.nextafter(99.,0.),False)]:
        s=event(n=11,edits=[(k,dict(close=value,low=98,high=100))])
        assert ('B' in s.decisions)==truth
    s=event(n=1)
    assert s.f.visit('U').repeated==1 and s.f.visit('U').first_run==1
    with pytest.raises(ValueError):
        verify(replace(s,decisions=()))
