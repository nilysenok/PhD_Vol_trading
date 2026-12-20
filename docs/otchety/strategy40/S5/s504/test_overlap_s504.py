"""Combine complete Q windows with feasible C118 signals on a single opening clock."""
from datetime import date,timedelta
from fractions import Fraction as Q
import pandas as pd
import pytest

from candidate.path import evening,clock
from conditional.schedule05 import address
from r05_adapter import PAPERS
from s504 import author, peer
from s504.artificial import window
from s504.rights import execute

D=date(2018,1,9)
NEXT=D+timedelta(days=1)
P=PAPERS[0]


def scenario(role,first,t):
    # First is the first available own opening after the 17:20 due time, if any that day.
    scan=author.scan if role=='author' else peer.scan
    signals={}
    bars=set()
    for d,k in [(D,16),(NEXT,t)]:
        rows=list(window(d,k,Q(5,2),98,2))
        signals[d,P]=scan(rows,d)[P]
        bars.update(b.time for b in rows if b.ticker==P)
        bars.add(address(d,k+2))
    bars.add(address(NEXT,45))
    if first is not None:
        bars.update((address(D,first),address(D,51)))
        if first<=47:
            bars.add(address(D,47))
            bars.add(address(NEXT,4))
    # Other C118 conditions are fixed true in the example. 17:40 must exist to form an event.
    exists=address(D,47) in bars
    event=pd.DataFrame([(P,pd.Timestamp(D),pd.Timestamp(address(D,48)),pd.Timestamp(address(D,47)))]
                      if exists else [],columns=['ticker','signal_date','signal_time','signal_start'])
    dates=evening(event)
    own=pd.DataFrame(dict(vremya=pd.DatetimeIndex(sorted(bars)),zapret_div=False))
    market={'bary':dict.fromkeys(PAPERS,own)}
    openings=clock(market)
    out={}
    for k in ('E_REF','E_A','A'):
        binary,orders=execute(market,role,k,signals,dates,openings)
        out[k]=binary[P],orders
    return out


@pytest.mark.parametrize('first',[45,46,47,48,49,None])
@pytest.mark.parametrize('slot',[16,32])
def test_scheduled(first,slot):
    a=scenario('author',first,slot)
    b=scenario('independent',first,slot)
    for k in a:
        assert (a[k][0]==b[k][0]).all()
        pd.testing.assert_frame_equal(a[k][1],b[k][1],check_exact=True)
    ref,joint,day=[a[k][1] for k in ('E_REF','E_A','A')]
    with_event=first is not None and first<=47
    assert len(ref)==int(with_event)
    assert (a['E_A'][0]==a['E_REF'][0]+a['A'][0]).all()
    assert len(joint)==len(day)+len(ref) and len(day)==2
    assert day.iloc[1].entry==address(NEXT,slot+2)
    if first:
        assert day.iloc[0].exit==address(D,first)
    else:
        assert day.iloc[0].result=='FORCED_OVERNIGHT'
        assert day.iloc[0].exit==address(NEXT,slot-15)
    if with_event:
        assert ref.iloc[0].known==address(D,48) and ref.iloc[0].entry==address(D,51)
        assert ref.iloc[0].exit==address(NEXT,4)
        assert ref.iloc[0].known>day.iloc[0].exit
        assert joint[joint.night].iloc[0].result=='CLOSED'
    else:
        assert not joint.night.any()
