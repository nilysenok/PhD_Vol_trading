"""Calendar, gaps, rights independent of future openings and price normalization."""
import json
import pandas as pd
import numpy as np
import pytest
from source_s605 import generate,route,execute,paper,SYMBOLS,QUOTES
from examples_s605 import tape,quote,example
from units01 import check_bars

FRI=pd.Timestamp("2018-02-16")
MON=pd.Timestamp("2018-02-19")
CAL=pd.DatetimeIndex([FRI,MON])
ROLES=("author","independent")


def day(d=FRI,opening=100.,end=1140):
    data=tape(example())
    data+=[(m,*quote(opening,v=0)) for m in range(1070,end,10)]
    frame=pd.DataFrame(data,columns=["minute",*QUOTES])
    return frame.assign(vremya=d+pd.to_timedelta(frame.minute,unit="m"),zapret_div=False)


def basket(raw):
    return {p:{"bars":raw} for p in SYMBOLS}


def full(*frames):
    return pd.concat(frames,ignore_index=True)


def row(b,role):
    f,t=next(paper(SYMBOLS[0],b,CAL,role))
    return pd.Series(f),t


@pytest.mark.parametrize("role",ROLES)
def test_independence(role):
    a,t=row(day(),role)
    assert a.A and a.B and a.C and a.first_A_minute== 1020
    assert a.source_id==t[0] and len(t[1].split(","))==47 and len(json.loads(t[3]))==13
    for scenario in (day(end=1070),day(opening=.1),full(day(),day(MON))):
        x,s=row(scenario,role)
        pd.testing.assert_series_equal(x,a)
        assert s==t
    group=basket(full(day(),day(MON)))
    group[SYMBOLS[-1]]={"bars":day(MON)}
    first=generate(role,group,CAL)["opportunities"]
    assert first.iloc[0].A and first.loc[(first.den==FRI)&first.ALL].shape[0]==16
    assert first.iloc[-2].missing==47 and first.iloc[-1].A
    group[SYMBOLS[-1]]={"bars":day(opening=1000.)}
    second=generate(role,group,CAL[:1])["opportunities"]
    pd.testing.assert_series_equal(first.iloc[0],second.iloc[0])


@pytest.mark.parametrize("role",ROLES)
def test_incomplete(role):
    f,t=row(day().query("minute!=840"),role)
    assert f.local_AU and f.local_CX and not f.local_BJ and not f.local_AD and f.state=="NOT_READY"
    assert not f.ALL and f.first_bad==24 and json.loads(t[2])[0]==[24]
    f,t=row(day().query("minute!=1060"),role)
    assert f.local_CX and not f.local_CY and not f.C
    with pytest.raises(ValueError):
        row(full(day(),day()),role)


def test_units():
    bars=day(pd.Timestamp("2015-01-20"))
    raw=bars.copy()
    raw[QUOTES[:4]]*=100
    raw["volume"]/=100
    check_bars("IRAO",raw,bars)
    for role in ROLES:
        a,b=[next(paper("IRAO",frame,pd.DatetimeIndex(["2015-01-20"]),role))[0]
             for frame in (raw,bars)]
        assert a["A"]==b["A"] and a["U"]==b["U"]*100 and a["old"]==b["old"]


@pytest.mark.parametrize("kind",["filled","pending","expired","div","next","gap","late"])
def test_orders(kind):
    friday = day(end=1100 if kind in ("expired","pending") else 1140)
    if kind=="div":
        friday.loc[friday.minute==1100,"zapret_div"]=True
    if kind=="next":
        friday = friday[friday.minute!=1100]
    monday=day(MON)
    if kind=="late":
        monday=monday[monday.minute>=1070]
    if kind=="gap":
        monday=day(MON+pd.Timedelta(days=1))
    bars=full(friday,monday) if kind!="pending" else full(friday)
    dates=pd.DatetimeIndex(bars.vremya.dt.normalize().unique())
    tables=[]
    for role in ROLES:
        context=basket(bars)
        base=generate(role,context,dates)
        e=route(base,"A")
        assert e.signal_time.iloc[0]==FRI+pd.Timedelta(minutes=1070)
        pos,items=execute(role,context,e)
        orders=items["orders"].loc[items["orders"].ticker==SYMBOLS[0]]
        target=kind if kind in ("expired","pending","div") else "filled"
        assert orders.status.iloc[0]==target
        if target=="filled":
            moves=items["ledger"]
            assert moves.timestamp.iloc[0]==FRI+pd.Timedelta(minutes=1110 if kind=="next" else 1100)
            minute={"gap":600,"late":1070}.get(kind,610)
            assert moves.timestamp.iloc[1]==dates[-1]+pd.Timedelta(minutes=minute)
            assert moves.price.iloc[0]==100.
            assert len(orders)==1
            if kind in ("next","filled"):
                assert items["decisions"].reason.iloc[1]=="occupied_or_closed_day"
        if target in ("expired","div"):
            assert len(orders)==2 and orders.status.iloc[1]=="filled"
        tables.append((items,pos))
    for k in tables[0][0]:
        pd.testing.assert_frame_equal(tables[0][0][k],tables[1][0][k],check_dtype=False)
    for ticker in SYMBOLS:
        assert np.array_equal(tables[0][1][ticker],tables[1][1][ticker])

@pytest.mark.parametrize("role",ROLES)
def test_sale_on_signal_clock(role):
    # With a complete grid an actual preceding sale must already be done by 10:10.
    # Isolate the clock with a deliberately external decision at the first next open.
    regular = full(day(),day(MON))
    tape = full(day(),day(MON).query("minute>=1070"))
    events = route(generate(role,basket(regular),CAL),"A")
    artificial = events.signal_date==MON
    events.loc[artificial,"bar"] = len(full(day()))-1
    _,state = execute(role,basket(tape),events)
    assert len(state["orders"])==17
    assert state["decisions"].reason.iloc[1]=="occupied_or_closed_day"
    assert state["ledger"].timestamp.iat[1]==MON+pd.Timedelta(minutes=1070)
