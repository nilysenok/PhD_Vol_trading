"""Decision order and unchanged raw indices, including the C118 evening source."""
from random import Random
import numpy as np
import pandas as pd
import pytest
import calendar_s607 as indexed
import stream_s607 as peer
from source_s607 import SCHEMAS
from events_s607 import SYMBOLS,QUOTES,STEP,EVENTS,paper,route
from fixture_s607 import DAY,MON,bar,pattern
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
        if minute not in (740,1060):
            continue
        session="DAY" if minute==740 else "NIGHT"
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


@pytest.mark.parametrize("ban,skip,status",[((),[15],"filled"),([16],[],"div"),((),[16],"expired")])
def test_miss(ban,skip,status):
    t=exercise(tape(skip=skip,ban=ban))
    assert t["orders"].status.tolist()==[status]
    assert t["decisions"].reason.tolist()==["selected","sold" if status=="filled" else "submitted"]
    if status=="filled":
        assert t["campaigns"].entered.iat[0]==DAY+76*STEP
        assert t["campaigns"].sold_at.iat[0]==DAY+104*STEP
    r=exercise(tape(skip=range(15,54)),horizon=MON)["orders"].iloc[0]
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
                        ban=[k for k in (16,50,51) if rand.random()<.15]) for d in days],
                  ignore_index=True)
    exercise(raw)


def fixture(name):
    old=DAY-pd.offsets.BDay()
    blocks=[]
    for d in pd.bdate_range(end=old,periods=24):
        changes={0:bar(100,h=103,l=97)}
        blocks.append(tape(d,change=changes))
    skip={44,45}
    if name=="no_signal":
        skip.add(46)
    if name=="no_fill":
        skip.update(range(50,54))
    if name=="miss_day":
        skip.add(16)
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
        record=next(paper(TICKER,frame,d,role))[0]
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


@pytest.mark.parametrize("price",[90.,100.,110.,112.,132.])
@pytest.mark.parametrize("missing", [False,True])
def test_order_after_gap(price,missing):
    from source_s607 import execute,index
    results=[]
    for role in ("author","independent"):
        change=dict(enumerate(pattern(8)))
        change[15]=bar(125)
        change[16]=bar(price,v=0)
        raw=tape(change=change,skip=[15] if missing else [])
        s=next(paper(TICKER,raw,pd.DatetimeIndex([DAY]),role))[0]
        events=route({"opportunities":pd.DataFrame([s])},"B",None)
        assert events.bar.iat[0]==14 and events.signal_time.iat[0]==DAY+75*STEP
        contexts={ticker:dict(bars=raw.copy()) for ticker in SYMBOLS}
        x,t=execute(role,contexts,events,index(role,contexts))
        assert t["orders"].status.tolist()==["filled"]
        assert t["campaigns"].entered.iat[0]==DAY+76*STEP
        assert t["ledger"].iloc[0,7]==price
        assert x[TICKER].sum()==28 and all(x[t].sum()==0 for t in SYMBOLS[1:])
        results.append(t)
    for k in SCHEMAS:
        pd.testing.assert_frame_equal(results[0][k],results[1][k],check_exact=True)


@pytest.mark.parametrize("buy_slot",[50,51,53,54])
def test_entry_cutoff_and_morning_lock(buy_slot):
    first=tape(skip=[14,*range(50,buy_slot)])
    raw=pd.concat([first,tape(MON)],ignore_index=True)
    data=exercise(raw)
    if buy_slot==54:
        assert data["orders"].status.tolist()==["expired","filled"]
        assert data["campaigns"].entered.iat[0]==MON+76*STEP
    else:
        assert data["campaigns"].entered.iat[0]==DAY+(60+buy_slot)*STEP
        assert data["decisions"].reason.tolist()==["selected","sold","sold"]
        assert data["campaigns"].sold_at.iat[0]==MON+61*STEP


@pytest.mark.parametrize("slot",[44,46,47,50])
def test_sale_priority(slot):
    t=exercise(tape(skip=range(44,slot)))
    assert t["campaigns"].sold_at.iat[0]==DAY+(60+slot)*STEP
    assert len(t["decisions"])==1+int(slot<=46)
    if slot<=46:
        assert t["decisions"].iloc[-1].sold and t["decisions"].iloc[-1].submitted


def test_saturday_and_weekend_carry():
    saturday=DAY+pd.Timedelta(days=1)
    raw=pd.concat([tape(skip=range(44,54)),tape(saturday),tape(MON)],ignore_index=True)
    e=schedule(raw)
    t=exercise(raw,e[e.signal_date!=saturday])
    assert t["campaigns"].sold_at.iat[0]==saturday+60*STEP
    assert t["campaigns"].weekdays.iat[0]==0
    assert t["campaigns"].entered.iat[1]==MON+76*STEP
