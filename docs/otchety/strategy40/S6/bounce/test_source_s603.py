"""Both schedules and order paths, including missing weekdays and a change of unit."""
import json
import pandas as pd
import numpy as np
import pytest
from source_s603 import generate,route,execute,paper,SYMBOLS,QUOTES
from test_bounce_s603 import tape,quote,past
from units01 import check_bars

FRI = pd.Timestamp("2018-02-16")
MON = pd.Timestamp("2018-02-19")
THU = FRI-pd.Timedelta(days=1)
CAL = pd.DatetimeIndex([FRI,MON])
ROLES = ("author","independent")


def day(d=FRI,opening=100.,end=1140):
    data = tape({0:quote(99),30:quote(101,h=104,l=100),46:quote(102)})
    if d==THU:
        data[30:]=past()
    data += [(m,*quote(opening,v=0)) for m in range(1070,end,10)]
    frame = pd.DataFrame(data,columns=["minute",*QUOTES])
    return frame.assign(vremya=d+pd.to_timedelta(frame.minute,unit="m"),zapret_div=False)


def basket(raw):
    return {p:{"bars":raw} for p in SYMBOLS}


def full(*frames):
    return pd.concat([day(THU),*frames],ignore_index=True)


def row(b,role):
    f,t = next(paper(SYMBOLS[0],b,CAL,role,[THU,*CAL]))
    return pd.Series(f),t


@pytest.mark.parametrize("role",ROLES)
def test_independence(role):
    a,t=row(full(day()),role)
    assert a.A and a.e==THU and a.j_minute==610 and a.inside_minute==620 and a.middle_minute==1070
    assert a.source_id==t[0] and len(t[1].split(","))==64 and len(json.loads(t[2]))==47
    for scenario in (full(day(end=1070)),full(day(opening=0.1)),full(day(),day(MON))):
        x,s=row(scenario,role)
        pd.testing.assert_series_equal(x,a)
        assert s==t
    group=basket(full(day(),day(MON)))
    group[SYMBOLS[-1]]={"bars":day(MON)}
    first=generate(role,group,CAL)["opportunities"]
    assert first.iloc[0].A and first.loc[(first.den==FRI)&first.ALL].shape[0]==16
    assert first.iloc[-2].missing==47 and first.iloc[-1].e_missing==17
    assert first.iloc[1].A and first.iloc[1].e==FRI and first.iloc[1].e_in_calendar
    group[SYMBOLS[-1]]={"bars":full(day(opening=1000.))}
    second=generate(role,group,CAL[:1])["opportunities"]
    pd.testing.assert_series_equal(first.iloc[0],second.iloc[0])


@pytest.mark.parametrize("role",ROLES)
def test_holiday(role):
    tuesday=MON+pd.Timedelta(days=1)
    bars=full(day(),day(tuesday))
    result=list(paper(SYMBOLS[0],bars,pd.DatetimeIndex([FRI,tuesday]),role))
    assert result[1][0]["e"]==MON and not result[1][0]["e_in_calendar"]
    assert result[1][0]["e_missing"]==17 and result[1][0]["missing"]==0


@pytest.mark.parametrize("role",ROLES)
def test_overlap(role):
    z=day()
    z.at[43,"vremya"]+=pd.Timedelta(seconds=1)
    with pytest.raises(ValueError):
        row(full(z),role)
    f,_=row(full(z.drop(index=44)),role)
    assert f.missing==2 and f.first_bad==43 and not f.ALL
    z=day()
    z.loc[z.minute.isin([610,1060]),"volume"]=0.
    f,_=row(full(z),role)
    assert f.zero==2 and f.missing==0 and f.first_bad==1 and not f.IN


def test_change():
    first=pd.Timestamp("2015-01-19")
    second=first+pd.Timedelta(days=1)
    bars=full(day())
    bars["vremya"]+=first-THU
    raw=bars.copy()
    mask=raw.vremya>=second
    raw.loc[mask,QUOTES[:4]]*=100
    raw.loc[mask,"volume"]/=100
    check_bars("IRAO",raw,bars)
    for role in ROLES:
        normalized=next(paper("IRAO",bars,pd.DatetimeIndex([second]),role))[0]
        wrong=next(paper("IRAO",raw,pd.DatetimeIndex([second]),role))[0]
        assert normalized["A"] and not wrong["A"] and wrong["F"]==normalized["F"]==100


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
