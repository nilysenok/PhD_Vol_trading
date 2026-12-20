"""Isolated resolution of invented requests and artificial opening times."""
from datetime import timedelta
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from candidate.path import Opening
from r05_adapter import PAPERS
from s507.examples import stamp
from s507.rights import clear,request,execute
from s507.test_calendar_s507 import D,event,P

NEXT=D+timedelta(days=1)


def resolve(slots,today=(D,),night=(),ban=(),last=None):
    own={stamp(d,i):Opening((d,i) in ban) for d,i in slots}
    stop=last or max(own)+timedelta(minutes=10)
    a,b=[clear(own,today,night,stop,role) for role in (True,False)]
    assert a==b
    return [v for k,v in a]


@pytest.mark.parametrize('slots,why',[
    ((6,8,45),'CLOSED'), ((6,7,9,45),'EXPIRED'), ((6,),'PENDING'),
    ((6,8),'CENSORED'), ((6,8,46),'LATE_EXIT'), ((6,8,48,51),'LATE_EXIT')])
def test_clock(slots,why):
    r=request(D,True)
    assert r==request(D,False)
    assert (r.known,r.target,r.expires,r.due)==tuple(stamp(D,i) for i in [7,8,8,45])
    assert resolve([(D,k) for k in slots])[0].reason==why


@pytest.mark.parametrize('at6,at8',[(False,False),(False,True),(True,False),(True,True)])
def test_bans(at6,at8):
    bans=[(D,i) for i,v in ((6,at6),(8,at8),(7,True)) if v]
    q=event(blocked=[stamp(d,k) for d,k in bans])
    assert 'B' in q.flags
    submits=[D] if 'B' in q.decisions else []
    out=resolve([(D,k) for k in (6,7,8,45)],submits,ban=bans)
    if at6:
        assert not out
    elif at8:
        assert out[0].reason=='BAN' and out[0].entry is None
    else:
        assert out[0].entry==stamp(D,8) and out[0].exit==stamp(D,45)


def test_late_day_then_night():
    day,night=resolve([(D,k) for k in (6,8,47,51)],night=[D])
    assert day.exit==stamp(D,47) and night.entry==stamp(D,51)
    day,=resolve([(D,k) for k in (6,8,48,51)])
    assert day.exit==stamp(D,48)
    # A hypothetical 17:50 request only tests ordering. The required 47 is absent.
    day,night=resolve([(D,k) for k in (6,8,48,51)],night=[D])
    assert night.reason=='OCCUPIED' and day.exit==stamp(D,48)


@pytest.mark.parametrize('early',[False,True])
def test_carry_day(early):
    new=range(1,9) if early else (7,8)
    a,b=resolve([(D,6),(D,8)]+[(NEXT,k) for k in new],today=[D,NEXT])
    assert a.reason=='FORCED_OVERNIGHT' and a.exit==stamp(NEXT,1 if early else 7)
    assert b.reason==('CENSORED' if early else 'OCCUPIED')
    # A sale only at 11:00 precludes the six-bar prefix independently of the occupied slot.
    if not early:
        assert not event(skips=[stamp(D,i) for i in range(1,7)]).flags


@pytest.mark.parametrize('early',[False,True])
def test_carry_night(early):
    new=range(1,9) if early else (7,8)
    a,b,c=resolve([(D,47),(D,51)]+[(NEXT,k) for k in [*new,45,47,51]],
                  today=[NEXT],night=[D,NEXT])
    assert a.exit==stamp(NEXT,4 if early else 7)
    assert b.reason==('CLOSED' if early else 'OCCUPIED')
    assert c.reason=='NIGHT_LOCK'


def test_vectors_without_trading_engine():
    stamps=[stamp(D,k) for k in (6,8,47,51)]+[stamp(NEXT,k) for k in (4,8,45)]
    opening={p:{t:Opening(False) for t in stamps} for p in PAPERS}
    market={'bary':{p:SimpleNamespace(vremya=stamps) for p in PAPERS}}
    nights={p:[D] if p==P else [] for p in PAPERS}
    plans={('B',p):[D,NEXT] if p==P else [] for p in PAPERS}
    for key,v in [('B',[0,1,0,0,0,1,0]),('E_REF',[0,0,0,1,0,0,0]),('E_B',[0,1,0,1,0,1,0])]:
        a,b=[execute(market,r,key,plans,nights,opening) for r in ('author','independent')]
        pd.testing.assert_frame_equal(a[1],b[1],check_exact=True)
        for p in PAPERS:
            np.testing.assert_array_equal(a[0][p],b[0][p])
            np.testing.assert_array_equal(a[0][p],v if p==P else np.zeros(len(stamps)))
