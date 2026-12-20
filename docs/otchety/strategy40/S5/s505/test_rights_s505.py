from datetime import date
from dataclasses import replace
from fractions import Fraction as Q
import sys
import pytest
from conditional.schedule05 import address
from candidate.path import Opening
from s505 import author,peer,events,intervals
from s505.artificial import window
from s505.schema import DAY


D=date(2018,1,16)
P='IRAO'


def pair(bars,d=D,lag=2):
    a=author.scan(bars,d,lag)
    b=peer.scan(bars,d,lag)
    assert a==b
    return a[P]


def play(bars,book='M',night=False,lag=2,additional=()):
    signals={D:pair(bars,lag=lag)}
    own={b.time:Opening(b.forbidden) for b in bars}
    own.update({address(D,k):Opening(False) for k in additional})
    args=(own,signals,[D] if night else [],book,lag)
    a=events.play(*args)
    assert a==intervals.resolve(*args)
    return list(a.values())


@pytest.mark.parametrize('t',range(5,11))
@pytest.mark.parametrize('mode',range(14))
def test_four_cells(t,mode):
    bars=list(window(D,P,t,mode))
    q=pair(bars)
    s=q.f
    state,k=divmod(mode,7)
    assert (s.t,s.u,s.f,s.pivot,s.depth,s.phase)==(t,100,98,99,1,'CONFIRM' if state else 'CANCEL')
    if k<4:
        assert (s.z,s.band,s.v,s.grid_v,s.grid_w)==(100.875,3,100.625,True,True)
        assert s.record==(k in (2,3)) and s.dips==(8 if k in (1,3) else 0)
    assert s.old==(k!=5) and s.local==(k not in (4,6))
    first,second=play(bars,'C')
    assert first.result==('CLOSED' if state else 'CANCEL') and first.accepted
    assert second.state==('Y' if state else 'X')
    assert second.result==('CLOSED' if k==3 else 'FILTER')
    assert second.accepted==(k==3)


@pytest.mark.parametrize('mode',range(14))
def test_roles_and_both_limits(mode):
    bars=list(window(D,P,5,mode))
    for book in DAY:
        a,b,c=play(bars,book,True,additional=(47,51))
        assert c.result=='CENSORED' and c.entry==address(D,51)
        assert a.entry==(address(D,8) if mode>=7 else None)
        assert b.release==(address(D,18) if b.accepted else None)
        assert b.accepted==(book in pair(bars).y if mode>=7 else book in pair(bars).x)


@pytest.mark.parametrize('j,mode,result,why,state',[
    (1,10,'NO_CONFIRM','NO_STATE|INCOMPLETE',''),
    (2,10,'CLOSED','INCOMPLETE','Y'),
    (3,10,'EXPIRED','NO_STATE|INCOMPLETE',''),
    (3,3,'CANCEL','INCOMPLETE','X'),
    (7,10,'LATE_EXIT','NO_STATE|INCOMPLETE',''),
    (8,10,'CLOSED','INCOMPLETE','Y'),
    (11,10,'CLOSED','INCOMPLETE','Y'),
    (12,10,'CLOSED','','Y'),(13,10,'CLOSED','','Y')])
def test_gaps(j,mode,result,why,state):
    bars=[b for b in window(D,P,5,mode) if b.time!=address(D,5+j)]
    a,b=play(bars)
    assert a.result==result and b.obstacles==why and b.state==state
    if j in (12,13):
        assert b.result==('EXPIRED' if j==13 else 'CLOSED')


@pytest.mark.parametrize('j,cause',[(0,'BAN_DECISION'),(1,'BAN_CONFIRM'),(3,'BAN'),
                                    (11,'BAN_DECISION'),(13,'BAN')])
def test_bans(j,cause):
    bars=list(window(D,P,5,10))
    bars[4+j]=replace(bars[4+j],forbidden=True)
    a,b=play(bars)
    assert (b if j>=11 else a).result==cause
    if j<11:
        assert not b.accepted and not b.state


def test_same_instant_and_stress():
    bars=list(window(D,P,5,10))
    a,b=play(bars[:11]+bars[16:])
    assert a.exit==address(D,17)
    assert b.obstacles=='NO_STATE|INCOMPLETE|OCCUPIED' and not b.accepted
    a,b=play(bars,lag=3)
    assert (a.entry,a.exit,b.entry,b.exit)==tuple(address(D,k) for k in (9,12,19,45))
    a,b=play(bars[:-1])
    assert b.result=='CENSORED'


def test_repeated_peak_and_no_later_q_from_filter():
    bars=list(window(D,P,5,10))
    for k in range(1,11):
        moved=bars.copy()
        moved[4]=replace(bars[4],high=Q('100.375'))
        moved[4+k]=replace(bars[4+k],high=Q('100.75'))
        f=pair(moved).f
        assert f.record and f.grid_w==(k<8)
    bars[7]=replace(bars[7],close=Q(102),high=Q(103))
    signal=pair(bars)
    assert signal.windows.count('Q')==2 and signal.f.t==5 and not signal.f.record
    assert len(play(bars))==2
    assert pair(bars[3:]).f.t==8


def test_pivot_and_failure_timing():
    bars=list(window(D,P,5,9))
    for j in (1,2,3,6,7):
        sample=bars.copy()
        sample[4+j]=replace(sample[4+j],close=Q('98.875'),low=Q(98))
        f=pair(sample).f
        assert f.dips==1<<(j-1) and f.phase==('CANCEL' if j==1 else 'CONFIRM')
    assert pair(bars).f.dips==0


@pytest.mark.parametrize('raw,band,ok',[
    ('100.25',1,False),('100.5',2,False),('101',3,False),('100.75',3,True),
    ('99.75',-1,True),('99.5',-2,True),('99',-3,True),('100',0,False),('101.5',4,True)])
@pytest.mark.parametrize('m',[1,100])
def test_grid(raw,band,ok,m):
    h,u=Q(raw),Q(100)
    assert author.spans(h,u,band,m)==peer.adjacent(h,u,band,m)==ok
    top=Q(str(sys.float_info.max))/m
    assert not author.spans(top,u,4,m) and not peer.adjacent(top,u,4,m)


def test_no_event_and_invalid():
    assert not pair([]).f.t
    bars=list(window(D,P,5,1))
    with pytest.raises(Exception):
        pair(bars+[bars[2]])
    for n in (0,1,2,3,4,5,7,10,14,15,16):
        sample=pair(bars[:n])
        assert sample.f.t==(5 if n>=5 else 0)
        if n<16:
            assert not sample.x and not sample.y
