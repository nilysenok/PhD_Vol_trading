"""Small memory-only calendar and causality checks."""
import pandas as pd
import pytest
import events_s606 as signals
from fixture_s606 import DAY,ZONE,block,bar,SYMBOLS
from test_signals_s606 import raw,ROLES
from test_clock_s606 import exercise,tape,STEP,MON
from coverage_s606 import MAIN,PAIRS,EXTRA
from source_s606 import ARM
from wave_s606 import pins


def test_pins():
    assert len(pins())==33 and len(set(ARM))==26
    assert len(PAIRS)==31 and len(MAIN)==2*14 and len(set(PAIRS+EXTRA))==43


@pytest.mark.parametrize("role",ROLES)
def test_neighbour(role,monkeypatch):
    end=pd.Timestamp("2018-02-19")
    sat=end-pd.Timedelta(days=2)
    friday=end-pd.Timedelta(days=3)
    monkeypatch.setattr(signals,"WEEKDAYS",pd.bdate_range("2018-02-13","2018-02-22"))
    def get(foreign,price):
        own=raw(prior=DAY-pd.Timedelta(days=3))
        own["vremya"]+=pd.Timedelta(days=3)
        calendar=[friday,end]
        context={s:{"bars":own} for s in SYMBOLS}
        if foreign:
            changed=raw(prior=DAY-pd.Timedelta(days=3),
                         extras=[(sat-pd.Timedelta(days=3)+69*STEP,*bar(price))])
            changed["vremya"]+=pd.Timedelta(days=3)
            context[SYMBOLS[1]]={"bars":changed}
            calendar.insert(1,sat)
        features=signals.generate(role,context,calendar)["opportunities"]
        return features[(features.ticker==SYMBOLS[0])&(features.den==end)].iloc[0]
    a=get(False,0)
    b=get(True,100)
    c=get(True,260)
    assert a.Q and a.A and not b.Q and b.cause=="prior" and b.own==friday
    pd.testing.assert_series_equal(b,c)


@pytest.mark.parametrize("kind",["oracle","matrix"])
def test_temporal_grid(kind):
    current=DAY if kind=="oracle" else pd.Timestamp("2017-03-03")
    old=current-pd.offsets.BDay()
    points=block(old,0,kind)+block(current,0,kind)
    frame=pd.DataFrame(points,columns=["vremya",*signals.QUOTES])
    dates=pd.bdate_range(old-pd.Timedelta(days=2),MON)
    union=pd.DatetimeIndex([old,current])
    a,b=[list(signals.paper(SYMBOLS[0],frame,dates,union,role)) for role in ROLES]
    pd.testing.assert_frame_equal(pd.DataFrame([x[0] for x in a]),pd.DataFrame([x[0] for x in b]))
    assert [r[1] for r in a]==[r[1] for r in b]
    assert sum(r[0]["Q"] for r in a)==1


def test_saturday_sale():
    sat=DAY+pd.Timedelta(days=1)
    raw=pd.concat([tape(skip=range(44,54)),tape(sat,skip=range(1,54)),tape(MON)],ignore_index=True)
    t=exercise(raw)
    assert t["campaigns"].weekdays.iat[0]==0 and t["decisions"].selected.tolist()==[True,True,False]


def test_night_ban_and_block():
    first=tape(skip=[8,50])
    second=tape(MON)
    r=exercise(pd.concat([first,second],ignore_index=True))
    assert r["orders"].status.tolist()==["filled"] and r["campaigns"].entered.iat[0]==DAY+111*STEP
    assert list(r["decisions"].reason)==["selected","sold","sold"]
    first.loc[first.vremya==DAY+111*STEP,"zapret_div"]=True
    r=exercise(pd.concat([first,second],ignore_index=True))
    assert r["orders"].status.tolist()==["div","filled"]
