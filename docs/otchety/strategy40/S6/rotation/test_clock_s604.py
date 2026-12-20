"""Artificial queues only. No raw-data reader and no strategy callbacks."""
from random import Random
import numpy as np
import pandas as pd
import pytest
import calendar_s604
import stream_s604
from events_s604 import generate,route,SYMBOLS,QUOTES,EVENTS,paper
from source_s604 import execute,SCHEMAS
from test_signal_s604 import prices,quote

FRI=pd.Timestamp("2018-02-16")
MON=pd.Timestamp("2018-02-19")
TICKER=SYMBOLS[0]
MIN=pd.Timedelta(minutes=1)
ROLES=("author","independent")


def day(d=FRI,skip=(),extra=None,ban=(),change=None,shift=None):
    rows=dict((i,tuple(data)) for i,*data in prices(change))
    rows.update({i:quote(99) for i in range(24,54)})
    rows.update(extra or {})
    points=[(d+MIN*(600+10*i+(shift or {}).get(i,0)),*x,i in ban) for i,x in rows.items() if i not in skip]
    return pd.DataFrame(points,columns=["vremya",*QUOTES,"zapret_div"])


def schedule(raw,name="E_A",nights=(),days=()):
    rows=[]
    for n in nights:
        ts=n+1060*MIN
        i=pd.DatetimeIndex(raw.vremya).get_loc(ts)
        rows.append((TICKER,"E"+str(n),"S6",i,ts,ts+10*MIN,n,True,0.,0.,"ready"))
    night=pd.DataFrame(rows,columns=EVENTS)
    dates=pd.DatetimeIndex(days or [FRI])
    copies=[]
    for role in ROLES:
        entries=[r for r,_ in paper(TICKER,raw,dates,role)]
        copies.append(route(dict(opportunities=pd.DataFrame(entries)),name,night))
    pd.testing.assert_frame_equal(*copies,check_exact=True)
    return copies[0]


def run(raw,name="E_A",nights=(),days=(),horizon=None):
    raw=raw.reset_index(drop=True)
    e=schedule(raw,name,nights,days)
    end=raw.vremya.iat[-1]+MIN*10 if horizon is None else horizon
    a,x=calendar_s604.simulate(raw,e,TICKER,end)
    b,y=stream_s604.simulate(raw,e,TICKER,end)
    np.testing.assert_array_equal(a,b)
    out={}
    for k,i,j in zip(SCHEMAS,x,y):
        out[k]=pd.DataFrame(i,columns=SCHEMAS[k])
        pd.testing.assert_frame_equal(out[k],pd.DataFrame(j,columns=SCHEMAS[k]),check_exact=True)
    return out


@pytest.mark.parametrize("i",[25,26,42,43])
@pytest.mark.parametrize("policy",["A","B","C"])
def test_trigger(i,policy):
    changes={1:quote(99,v=13),18:quote(99,l=98,h=99.5),20:quote(99.25),23:quote(99.75,h=99.875)}
    v={"A":100,"B":104,"C":98.875}[policy]
    t=run(day(change=changes,extra={i:quote(v,v=0)}),policy)
    rec=t["campaigns"].iloc[0]
    assert rec.entered==FRI+850*MIN and rec.cap==FRI+1050*MIN
    assert rec.sold_at==rec.due==FRI+MIN*(620+10*i)
    assert rec.trigger_bar==(i if i<43 else -1)
    assert t["ledger"].reason.tolist()==["entry","early" if i<43 else "cap"]


@pytest.mark.parametrize("slot",[24,25,26,45,46,50])
def test_opening_gaps(slot):
    t=run(day(skip=[slot],extra={25:quote(99,v=0)}))
    if slot==25:
        assert t["orders"].status.tolist()==["expired"] and not len(t["campaigns"])
    else:
        rec=t["campaigns"].iloc[0]
        assert rec.entered==FRI+850*MIN and rec.sold_at==FRI+MIN*(1060 if slot==45 else 1050)


@pytest.mark.parametrize("blocked",["sold","submitted"])
def test_priority(blocked):
    args=dict(sold=dict(extra={25:quote(100)}),submitted=dict(ban=[25]))
    t=run(day(**args[blocked]),nights=[FRI])
    rec=t["decisions"].iloc[-1]
    assert rec.reason==blocked and rec.submitted and not rec.selected


def test_missing_night_decision():
    raw=day(skip=[45,46])
    t=run(raw)
    assert t["campaigns"].sold_at.iloc[0]==FRI+1070*MIN
    assert len(t["decisions"])==1
    assert FRI+1060*MIN not in set(raw.vremya)
    t=run(day(skip=[45]),nights=[FRI])
    assert t["campaigns"].sold_at.iloc[0]==FRI+1060*MIN
    assert t["decisions"].reason.tolist()==["selected","sold"]


def test_carry():
    f=day(skip=range(45,54),extra={25:quote(101)})
    m=day(MON)
    raw=pd.concat([f,m])
    fast=run(raw,days=[FRI,MON],nights=[MON])
    slow=run(raw,name="E_HA",days=[FRI,MON],nights=[MON])
    assert fast["campaigns"].entered.tolist()==[FRI+850*MIN,MON+850*MIN]
    assert slow["campaigns"].sold_at.tolist()==[MON+600*MIN]
    assert slow["decisions"].reason.tolist()==["selected","sold","sold"]
    assert fast["decisions"].reason.tolist()==["selected","selected","sold"]


@pytest.mark.parametrize("n", [6,7])
def test_six(n):
    when=FRI+pd.offsets.BDay(n)
    t=run(pd.concat([day(skip=range(45,54)),day(when)]))
    rec=t["campaigns"].iloc[0]
    assert rec.weekdays==n and rec.over6==(n>6) and rec.beyond_time==(n>6)
    assert rec.sold_at==when+600*MIN and rec.sixth==pd.Timestamp("2018-02-26 10:00")
    edge=run(day(skip=range(45,54)))["campaigns"].iloc[0]
    assert edge.exit_bar==-1 and pd.isna(edge.sold_at) and edge.weekdays==0


def test_weekend():
    sat=FRI+pd.Timedelta(days=1)
    rec=run(pd.concat([day(skip=range(45,54)),day(sat)]))["campaigns"].iloc[0]
    assert rec.sold_at==sat+600*MIN and not rec.weekdays


def test_delayed_inside_open():
    raw=day(skip=[26],extra={25:quote(101)},shift={25:5})
    rec=run(raw)["campaigns"].iloc[0]
    assert rec.entered==FRI+855*MIN and rec.sold_at==FRI+1050*MIN
    t=run(day(skip=[26],extra={25:quote(99,v=0),27:quote(100)}))
    assert t["campaigns"].iloc[0].sold_at==FRI+890*MIN


@pytest.mark.parametrize("start,status",[(50,"filled"),(53,"filled"),(54,"expired")])
def test_evening(start,status):
    raw=pd.concat([day(change={13:quote(104)},skip=range(50,start)),day(MON)])
    t=run(raw,nights=[FRI],days=[FRI,MON])
    assert t["orders"].status.iloc[0]==status
    if status=="filled":
        rec=t["campaigns"].iloc[0]
        assert rec.entered==FRI+(600+10*start)*MIN and rec.sold_at==MON+610*MIN
        assert t["decisions"].reason.iloc[1]=="sold"


def test_own_end():
    r=run(day(skip=range(24,54)),horizon=MON)["orders"].iloc[0]
    assert r.status=="pending" and r.common_status=="expired"
    r=run(day(skip=range(25,54)),nights=[],horizon=MON)["orders"].iloc[0]
    assert r.status=="pending" and r.common_status=="expired"


def test_neighbour_future():
    def contexts(raw):
        return {k:dict(bars=raw) for k in SYMBOLS}
    base=contexts(day())
    changed=contexts(day(skip=[24,25],ban=[26],extra={27:quote(201)}))
    changed[SYMBOLS[1]]=dict(bars=day(skip=[0]))
    for role in ROLES:
        own=generate(role,base,[FRI])
        other=generate(role,changed,[FRI])
        for k in own:
            pd.testing.assert_series_equal(own[k].iloc[0],other[k].iloc[0])
        assert not other["opportunities"].iloc[1].A
        events=route(own,"A",None)
        x,e=execute(role,base,events)
        assert len(e["orders"])==17 and sum(map(np.sum,x.values()))==17*20


@pytest.mark.parametrize("case",range(16))
def test_mix(case):
    rd=Random(604+case)
    frames=[]
    dates=pd.bdate_range(FRI,periods=10)
    for d in dates:
        frames.append(day(d,skip=[j for j in range(24,54) if rd.random()<.25 and j!=46],
                         extra={j:quote(rd.choice([99,101])) for j in range(24,54)},
                         ban=[25] if rd.random()<.2 else [],
                         change={14:quote(100 if rd.random()<.3 else 99)}))
    run(pd.concat(frames),nights=list(dates),days=list(dates))


def test_isolated_simultaneous_open_without_eligible_night():
    # Explicit event exercising only the queue, not a C118 crossing.
    f=day(skip=range(45,54))
    m=day(MON,skip=range(46))
    raw=pd.concat([f,m],ignore_index=True)
    t=run(raw,nights=[MON],days=[FRI])
    assert t["campaigns"].sold_at.iloc[0]==MON+1060*MIN
    assert t["decisions"].reason.tolist()==["selected","sold"]
    # With one pre-open event injected at an arbitrary common timestamp, both
    # state machines must still block the buy. This is not a realizable S6-04 pair.
    g=day()
    e=schedule(g,nights=[FRI])
    e.loc[1,"signal_time"]=FRI+1050*MIN
    e.loc[1,"bar"]=44
    for engine in (calendar_s604,stream_s604):
        _,tables=engine.simulate(g,e,TICKER,FRI+1140*MIN)
        assert tables[0][1][6]=="holding_day"
        assert tables[2][-1][2]==FRI+1050*MIN


@pytest.mark.parametrize("role",ROLES)
def test_invalid(role):
    for frame in [day(shift={23:1}),day(change={1:quote(100,l=101)}),
                  day(change={0:quote(100,v=-1)})]:
        with pytest.raises(ValueError):
            next(paper(TICKER,frame,[FRI] if role=="independent" else pd.DatetimeIndex([FRI]),role))
    broken={p:dict(bars=day()) for p in SYMBOLS[:-1]}
    with pytest.raises(ValueError):
        generate(role,broken,[FRI])
