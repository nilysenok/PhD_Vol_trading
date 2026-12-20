"""Decision order and unchanged raw indices, including the C118 evening source."""
from random import Random
import numpy as np
import pandas as pd
import pytest
import calendar_s606 as indexed
import stream_s606 as peer
from source_s606 import SCHEMAS
from events_s606 import SYMBOLS,QUOTES,STEP,EVENTS,paper,route
from fixture_s606 import DAY,MON,bar,pattern,ZONE
from c118_pipeline import SourceCache,evaluate
from c118_independent_pipeline import SourceCache as Other

TICKER=SYMBOLS[0]


def tape(d=DAY,skip=(),ban=(),change=None):
    rows=dict.fromkeys(range(54),bar(100))
    rows.update({k:v for k,v in (change or {}).items()})
    return pd.DataFrame([(d+(60+i)*STEP,*v,i in ban) for i,v in rows.items() if i not in skip],
                        columns=["vremya",*QUOTES,"zapret_div"])


def schedule(raw):
    dates=raw.vremya.dt.normalize()
    events=[]
    for i,ts in enumerate(raw.vremya):
        minute=ts.hour*60+ts.minute
        if minute not in (680,1060):
            continue
        session="DAY" if minute==680 else "NIGHT"
        events.append((TICKER,str(ts),"S6",i,ts,ts+STEP,dates.iat[i],True,0.,0.,"test",session))
    return pd.DataFrame(events,columns=[*EVENTS,"session"])


def exercise(raw,e=None,horizon=None):
    end=raw.vremya.iat[-1]+STEP if horizon is None else horizon
    args=raw,schedule(raw) if e is None else e,TICKER,end
    results=[indexed.simulate(*args),peer.simulate(*args),peer.simulate(*args,peer.OpeningIndex(raw))]
    out={}
    for pos,events in results:
        np.testing.assert_array_equal(pos,results[0][0])
        for k,r,ref in zip(SCHEMAS,events,results[0][1]):
            out[k]=pd.DataFrame(r,columns=SCHEMAS[k])
            pd.testing.assert_frame_equal(out[k],pd.DataFrame(ref,columns=SCHEMAS[k]),check_exact=True)
    return out


@pytest.mark.parametrize("ban,skip,status",[((),[9],"filled"),([10],[],"div"),((),[10],"expired")])
def test_miss(ban,skip,status):
    t=exercise(tape(skip=skip,ban=ban))
    assert t["orders"].status.tolist()==[status]
    assert t["decisions"].reason.tolist()==["selected","sold" if status=="filled" else "submitted"]
    if status=="filled":
        assert t["campaigns"].entered.iat[0]==DAY+70*STEP
        assert t["campaigns"].sold_at.iat[0]==DAY+104*STEP
    r=exercise(tape(skip=range(9,54)),horizon=MON)["orders"].iloc[0]
    assert r.status=="pending" and r.common_status=="expired"


@pytest.mark.parametrize("days",[1,6,7])
def test_carry(days):
    at=DAY+pd.offsets.BDay(days)
    f=tape(skip=range(44,54))
    raw=pd.concat([f,tape(at)],ignore_index=True)
    t=exercise(raw)
    a=t["campaigns"].iloc[0]
    assert a.sold_at==at+60*STEP and a.weekdays==days and a.over6==(days>6)
    assert t["decisions"].reason.tolist()==["selected","sold","sold"]
    assert pd.isna(exercise(f)["campaigns"].sold_at.iat[0])


@pytest.mark.parametrize("n",range(16))
def test_interleaving(n):
    rand=Random(n+1606)
    days=pd.bdate_range(DAY,periods=12)
    raw=pd.concat([tape(d,skip=[j for j in range(54) if rand.random()<.38],
                        ban=[k for k in (10,50,51) if rand.random()<.15]) for d in days],
                  ignore_index=True)
    exercise(raw)


def fixture(name):
    old=DAY-pd.offsets.BDay()
    blocks=[]
    for d in pd.bdate_range(end=old,periods=24):
        changes={0:bar(100,h=103,l=97)}
        if d==old:
            changes.update({41+i:bar(v) for i,v in enumerate(ZONE)})
            changes.update({k:bar(100.5) for k in range(47,54)})
        blocks.append(tape(d,change=changes))
    skip={44,45}
    if name=="no_signal":
        skip.add(46)
    if name=="no_fill":
        skip.update(range(50,54))
    if name=="miss_day":
        skip.add(10)
    x=dict(enumerate(pattern(8)))
    x[38]=bar(140,v=18)
    blocks.extend([tape(skip=skip,change=x),tape(MON)])
    return pd.concat(blocks,ignore_index=True)


def reference(market,role):
    if role=="author":
        c=SourceCache()
        damage=c.bind(market)
        return evaluate(c.contexts,"C118:S6-1",0,damage)["events"]
    return Other().source(market,"C118:S6-1",0)["events"]


@pytest.mark.parametrize("case",["normal","no_fill","no_signal","miss_day"])
def test_reference(case):
    outputs=[]
    for role in ("author","independent"):
        frame=fixture(case)
        market=dict(bary={k:frame.copy() for k in SYMBOLS})
        ref=reference(market,role)
        ref=ref[ref.ticker==TICKER]
        assert len(ref)==int(case!="no_signal")
        d=pd.DatetimeIndex([DAY])
        record=next(paper(TICKER,frame,d,pd.DatetimeIndex(frame.vremya.dt.normalize().unique()),role))[0]
        events=route({"opportunities":pd.DataFrame([record])},"E_A",ref)
        assert events.iloc[0].session=="DAY"
        evening=exercise(frame,events[events.session=="NIGHT"])
        combined=exercise(frame,events)
        assert combined["orders"].status.tolist()==["expired" if case=="miss_day" else "filled"]
        assert len(evening["campaigns"])==int(case in ("normal","miss_day"))
        if case!="miss_day":
            sale=DAY+(107 if case=="no_signal" else 106)*STEP
            assert combined["campaigns"].sold_at.iat[0]==sale
        if len(evening["campaigns"]):
            assert evening["campaigns"].sold_at.iat[0]==MON+61*STEP
        outputs.append(combined["orders"])
    pd.testing.assert_frame_equal(*outputs)
