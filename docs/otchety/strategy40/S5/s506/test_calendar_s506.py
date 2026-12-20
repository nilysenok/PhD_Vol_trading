"""Finite local datasets. No real market reader, no strategy entry point."""
from datetime import date,datetime,timedelta
from itertools import groupby
import numpy as np
import pandas as pd
import pytest

from candidate.projection import Panel,FIELDS
from conditional.schedule05 import address
from r05_adapter import PAPERS,TRADE,END
from s506 import author, peer
from s506.artificial import week,EXPECTED
from s506.engine import verify_bans, dense, sparse
from s506.schema import Feed, scale, verify
from s506.coverage import memberships,LABELS

D=date(2015,1,21)


def panel(datasets,role='author',blocked=()):
    days={}
    raw={}
    market={}
    ban={}
    for p in PAPERS:
        records=sorted(datasets.get(p,[]))
        axis=[r[0] for r in records]
        if any(b-a<timedelta(minutes=10) for a,b in zip(axis,axis[1:])):
            raise ValueError('time overlap')
        raw[p]=dict(vremya=np.array(axis,dtype=object))
        market[p]={}
        ban[p]=np.array([stamp in blocked for stamp in axis],bool)
        for j,k in enumerate((*FIELDS,'volume'),1):
            values=np.array([r[j] for r in records],float)
            units=np.array([scale(p,r[0].date()) for r in records])
            raw[p][k]=values/units if k=='volume' else values*units
            if k!='volume':
                market[p][k]=raw[p][k]/units
        for day,index in groupby(range(len(axis)),lambda i:axis[i].date()):
            seq=list(index)
            days.setdefault(day,{})[p]=seq[0],seq[-1]+1
    return Panel(days,raw,ban,market,{},role)


def run(data,days,p='AFLT',blocked=(),need_shadow=False):
    a=panel(data,'author',blocked)
    b=panel(data,'independent',blocked)
    want=set(days)
    def grab(mod,inputs):
        out={}
        for d,s,x,y in mod.scan(Feed(inputs)):
            if d in want and s==p:
                verify(x)
                verify(y)
                out[d]=(x,y)
                if out.keys()==want:
                    break
        return out
    left,right=grab(author,a),grab(peer,b)
    assert left==right and left.keys()==want
    return left if need_shadow else [left[d][0] for d in days]


def change(bars,stamp,**updates):
    names=['time','open','high','low','close','volume']
    result=list(bars)
    j=next(j for j,r in enumerate(result) if r[0]==stamp)
    item=dict(zip(names,result[j]))
    item.update(updates)
    assert 0<item['low']<=min(item['open'],item['close'])<=max(item['open'],item['close'])<=item['high']
    result[j]=tuple(item[k] for k in names)
    return result


def event(i,*,edits=(),skip=(),extra=(),p='AFLT',day=D,blocked=()):
    bars=list(week(day,i))
    if day.weekday()==1:
        bars=[(t-timedelta(days=2) if t.weekday()==6 else t,*v) for t,*v in bars]
    for k,kw in edits:
        bars=change(bars,address(day,k),**kw)
    data={p:[r for r in bars if r[0] not in {address(day,k) for k in skip}]+list(extra)}
    return run(data,[day],p,blocked)[0]


def test_examples_and_pairs():
    seen={}
    observed=[]
    for i,expected in enumerate(EXPECTED):
        q=event(i)
        assert ''.join(str(int(k in q.decisions)) for k in 'ABC')==expected
        assert not q.f.missing and q.f.current==4095
        observed.append((D,PAPERS[i],q,q))
        seen[i]={label:(g,depth,a) for label,_,g,depth,a in memberships(q)}
    pairs=[(0,1),(0,1),(0,2),(3,4),(3,4),(3,6),(3,9),(3,7),(3,7),(6,8),(3,9),
           (0,1),(0,2),(3,9),(3,5),(3,6),(3,7),(6,8),(3,9),(6,10)]
    assert len(pairs)==len(LABELS)
    for k,(a,b) in zip(LABELS,pairs):
        assert seen[a][k][:-1]==seen[b][k][:-1] and seen[a][k][-1]==1 and seen[b][k][-1]==0
    x,a=dense(observed)
    y,b=sparse(observed)
    assert x.equals(y) and all(a[k].equals(b[k]) for k in a)


def test_changes_within_first_hour():
    q=event(5,edits=[(3,dict(close=99.875))])
    assert q.f.first==3 and not q.f.recovery
    for v in (99.75,99.875):
        q=event(3,edits=[(2,dict(close=99.875)),(6,dict(close=v))])
        assert q.f.first==2 and q.f.crossings==(4 if v==99.75 else 68)
        assert q.f.recovery==('B' in q.decisions)==(v>99.75)
    q=event(10,edits=[(1,dict(close=100.25))])
    assert q.f.prior_u&2 and 'C' not in q.decisions


def test_causal_prefix():
    q=event(3)
    assert q==event(3,skip=(13,))==event(3,skip=range(13,47))
    assert q==event(3,edits=[(13,dict(open=90,low=89)),(14,dict(high=150,low=77,volume=0))])
    assert q==event(3,blocked=[address(D,14)])
    a=event(3,blocked=[address(D,12)])
    assert a.f.missing==512 and not a.decisions
    for k in range(1,13):
        b=event(3,skip=[k])
        assert b.f.missing&128 and not b.decisions
    a=event(3,edits=[(8,dict(volume=0))])
    assert a.f.zero==128 and a.decisions==q.decisions
    z=event(3,edits=[(k,dict(low=99.875,high=99.875)) for k in range(7,11)])
    assert z.f.missing==256 and not z.decisions


def test_full_open_previous_and_afterhours():
    before=address(D,1)-timedelta(minutes=10)
    q=event(3,extra=[(before,100.5,101,99,100,1)])
    assert q.f.early and q.f.open1==99.625 and 'A' in q.decisions and 'B' not in q.decisions
    stamp=address(D-timedelta(days=1),53)
    for a,b,c in [(101,99.5,99.75),(100,98,99.75),(100,99.5,99.875)]:
        q=event(3,extra=[(stamp,99.75,a,b,c,1)])
        assert q.f.last_e==elapsed(stamp) and q.f.prev_close==99.75
        assert (q.f.u,q.f.l,q.f.p)==(a,b,c)


def elapsed(t):
    return t.hour*3600+60*t.minute


@pytest.mark.parametrize('day',[date(2015,1,14),date(2015,1,20),date(2015,1,21),date(2015,1,28)])
def test_irao(day):
    q=event(11,day=day,p='IRAO')
    assert not q.f.missing and q.f.op==0 and q.f.gap==0 and q.f.p==q.f.o==99.75
    assert q==event(11,day=day)
    assert event(0,day=day,p='IRAO').f.can_a


def test_previous_two_calendar_rules():
    d=date(2015,1,12)
    bars=[(t-timedelta(days=2) if t.date()<d else t,*v) for t,*v in week(d,3)]
    p,q=PAPERS[:2]
    base=run({p:bars,q:bars},[d])[0]
    assert base.f.e=='2015-01-09' and base.f.f=='2015-01-08' and base.decisions
    extra=(address(d-timedelta(days=2),1),99,99,99,99,0)
    data={p:bars+[extra],q:bars}
    x=run(data,[d],p)[0]
    assert x.f.own_e=='2015-01-10' and x.f.missing&6==6 and not x.decisions
    assert run(data,[d],q)[0]==base
    lost=address(d-timedelta(days=3),5)
    x=run({p:[r for r in bars if r[0]!=lost],q:bars},[d])[0]
    assert x.f.core_e==46 and x.f.missing==8
    for k in [None,51]:
        keep=[r for r in bars if r[0].date()!=lost.date()]
        if k:
            keep.append((address(lost.date(),k),99,99,99,99,0))
        x=run({p:keep,q:bars},[d])[0]
        assert not x.decisions and x.f.missing&8
        assert bool(x.f.missing&2)==(k is None)
    shifted=[(t+timedelta(days=1) if t.date()>=d else t,*v) for t,*v in bars]
    assert run({p:shifted},[d,d+timedelta(days=1)])[1]==base


def test_barrier_and_no_history_beyond():
    d=date(2015,1,7)
    bars=list(week(d,3))+list(week(d-timedelta(days=7),5))[:94]
    blocker=(address(date(2015,1,2),1),99.75,100,99.5,99.75,1)
    a,b,c=run({'AFLT':bars+[blocker]},[date(2015,1,5),date(2015,1,6),d])
    assert a.f.missing&8 and b.f.missing&16 and c.decisions
    with pytest.raises(ValueError,match='overlap'):
        panel({'AFLT':bars+bars[:1]})


def test_bans_must_be_on_the_existing_date():
    days=pd.to_datetime(['2015-01-02','2015-01-06','2015-01-06'])
    market={'bary':{p:pd.DataFrame(dict(den=days,zapret_div=[False,p=='IRAO',p=='IRAO']))
                    for p in PAPERS}}
    def actions(v):
        return pd.DataFrame(dict(ticker=['IRAO'],last_cum=[pd.Timestamp(v)]))
    verify_bans(market,actions('2015-01-06'))
    with pytest.raises(ValueError,match='last_cum'):
        verify_bans(market,actions('2015-01-05'))
    market['bary']['IRAO']['zapret_div']=[True,False,False]
    with pytest.raises(ValueError,match='shifted'):
        verify_bans(market,actions('2015-01-06'))


def test_gap_equalities_with_one_quote_at_ulp():
    from math import nextafter, inf
    for level in [99.5,99.75,100.,100.25]:
        for value in (nextafter(level,0.),level,nextafter(level,inf)):
            q=event(3,edits=[(1,dict(open=value))])
            assert ('GA' in q.decisions)==(value>100.25)
            assert ('GC' in q.decisions)==(99.5<value<100.)
            assert ('GB' in q.decisions)==(value<99.75)


def test_opening_before_10_need_core_one():
    r=(address(D,1)-timedelta(minutes=10),99.875,100.,99.,99.875,0)
    q=event(3,extra=[r],skip=[1])
    assert q.f.o==99.875 and q.f.missing&128 and not q.decisions


def test_ticker_permutation():
    data={p:list(week(D,i)) for i,p in enumerate(PAPERS)}
    x=run(data,[D],p=PAPERS[0])
    y=run(dict(reversed(list(data.items()))),[D],p=PAPERS[0])
    assert x==y


def test_duplicate_overlap_in_actual_adapter():
    from r05_adapter import check_times
    for t in (0,9):
        x=pd.to_datetime(['2014-01-03','2014-01-03 00:%02d'%t],format='mixed')
        with pytest.raises(ValueError,match='overlap|order'):
            check_times(x,'fixture',m10=True)
