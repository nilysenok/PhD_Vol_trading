"""Small signed examples only, no project data or book callbacks."""
from itertools import combinations
from math import fsum
import numpy as np
import pandas as pd
import pytest
import measure_s607 as measure
from cohorts_s607 import ranked,h,bounds,upper,compare_days,terms
from night_s607 import classify,breakdown,threshold,compare_common
from types import SimpleNamespace


def example(i,value,session="DAY",carry=False):
    return dict(t="AFLT",at=i,price=10.,exit=21,session=session,rank=i,removed=False,
                rf=.001,K5=0. if i==0 else value,gross=value+.001,net=value,move=-value,dv=0.,fee=.001,
                xs=value-.001,carry=carry,tape=(i,))


@pytest.mark.parametrize("size",[0,1,2,9,10,11,29,30,31,50])
@pytest.mark.parametrize("locked",[0,2,11])
def test_maximum(size,locked):
    pool=[example(i,(i%11)-6) for i in range(size)]
    fixed=[example(i+size,(-1)**i,"NIGHT") for i in range(locked)]+[example(133,17,carry=True)]
    for k in {0,min(2,size),size}:
        best=max(fsum(x["net"] for x in ranked([*choice,*fixed[:-1]])[h(locked+k):])+17
                 for choice in combinations(pool,k))
        assert upper(pool,k,fixed,"K5")==best


@pytest.mark.parametrize("field",["posting_changed","funding_changed","queue_changed","conditional",
                                  "night_or_carry_changed","new_entry"])
def test_constraints(field):
    right={i:example(i,value) for i,value in enumerate([-2,-7,-12])}
    left={i:dict(right[i]) for i in (0,1)}
    if field=="funding_changed":
        left[1]["rf"]+=.01
    if field=="posting_changed":
        left[1]["tape"]=(9,)
    if field=="night_or_carry_changed":
        right[2]["session"]="NIGHT"
    if field=="new_entry":
        left[3]=example(3,5.)
    result=bounds(left,right,compare_days(left,right),field=="queue_changed")
    assert result["status"]==field
    if field=="conditional":
        assert result["upper_net"]==pytest.approx(-9/17) and result["upper_K5"]==pytest.approx(-7/17)
        assert result["upper_move"]==pytest.approx(19/17)
    else:
        assert result["upper_xs"] is None


@pytest.mark.parametrize("x,y,free,buy,early,label",[
    (1,1,1,0,0,"common"),(0,1,1,0,0,"chain_gain"),(1,0,0,1,1,"chain_loss"),
    (1,0,1,0,0,"failed_day"),(1,0,1,1,1,"sold_day"),(1,0,1,1,0,"held_day"),
    (0,0,1,1,1,"other_day")])
def test_cases(x,y,free,buy,early,label):
    r=SimpleNamespace(night_REF=x,night_E_A=y,free_REF=free,free_E_A=True,
            ask_night_E_A=y,select_E_A=not y,REF=x,sold_early=early,fill_E_A=buy)
    assert classify(r,"E_A")==label


def money(name,index,return_,night=False):
    d=pd.Timestamp("2018-03-01")+pd.Timedelta(days=index)
    return dict(path=name,t="AFLT",den=d,source_id=str(index),part="R1",entry=d+pd.Timedelta(hours=18 if night else 12,minutes=40),
                exit=d+pd.Timedelta(hours=34 if night else 17,minutes=20),closed_same=not night,session="NIGHT" if night else "DAY",
                price=100.,net=return_,xs=return_-.001,fee=.001,gross=return_+.001,rf=.001,dv=0.,gn=0.,gi=0.,b=return_+.001)


@pytest.mark.parametrize("sold",[False,True])
def test_night_reconciliation(sold):
    r=dict(ticker="AFLT",source_id="0",den=pd.Timestamp("2018-03-01"),night_REF=True,REF=True,free_REF=True,ask_night_REF=True)
    records=[money("REF",0,-.002,True)]
    flow=[]
    for p in measure.PATHS[13:]:
        r.update({"night_"+p:False,"free_"+p:True,"ask_night_"+p:False,"select_"+p:True,"fill_"+p:sold})
        if sold:
            records.append(money(p,0,.002))
        flow.append(dict(path=p,den=r["den"],source_id="0",session="DAY",selected=True,own="filled" if sold else "expired"))
    fills=pd.DataFrame(records)
    active=fills.assign(id=fills.index,date=fills.den)
    reserve=pd.DataFrame([dict(path=k,negative=0,part="R") for k in measure.PATHS])
    m=breakdown(pd.DataFrame(flow),pd.DataFrame([r]),fills,active,reserve)["entry_bridge"]
    full=m[m.part=="R"]
    assert full.direct.eq(1).all() and full.status.eq("conditional").all()
    assert np.allclose(full.fixed_X,(.004 if sold else .003)/17.)
    z=threshold(fills,active)
    t=z[z.path.eq("E_A")&z.part.eq("R")].iloc[0]
    assert t.sides==2*int(sold)
    assert t.gap==pytest.approx(-40) if sold else pd.isna(t.gap)


@pytest.mark.parametrize("offset",[0.,.00005])
def test_common_cancelling_costs(offset):
    fills=pd.DataFrame([money(p,i,.01,True) for p in ("REF","E_A") for i in (0,1)])
    tape=fills.assign(id=fills.index,date=fills.den)
    for i,shift in ((2,offset),(3,-offset)):
        tape.loc[i,"rf"]+=shift
        tape.loc[i,"xs"]-=shift
    assert fsum(tape.rf[:2])==fsum(tape.rf[2:])
    n=2*int(offset>0.)
    assert compare_common(fills[:2],fills[2:],tape)==(n,n)


@pytest.mark.parametrize("role",["R","R1","R2"])
def test_rank_edge(role):
    row=money("A",0,.01)
    fills=pd.DataFrame([row])
    active=fills.assign(id=0,date=fills.den)
    ranks=pd.DataFrame([dict(path="A",part=p,ticker="AFLT",vhod=row["entry"],rank=1,removed=True,value=.01)
                        for p in ("R","R1")])
    v=terms(fills,active,ranks,role)
    assert len(v["A"])==int(role!="R2")
    if role!="R2":
        assert next(iter(v["A"].values()))["K5"]==0.


def test_drawdowns():
    from risk_s607 import shared,scale
    assert scale(0.,2.)==(None,None) and scale(.1,.2)==(1.,.5)
    daily=[]
    totals=[]
    for i,k in enumerate(measure.PATHS):
        for d in ("2018-01-03","2019-01-04"):
            daily.append(dict(i=i,d=d,net=-.01*i,xs=-.011*i,exp=float(i>0)))
        for part,n in (("R",2),("R1",1),("R2",1)):
            totals.append(dict(path=k,part=part,net=-.01*i*n/17,xs=-.011*i*n/17,K5=0.))
    out=shared(dict(D=pd.DataFrame(daily)),pd.DataFrame(totals))
    assert len(out["joint"])==900
    assert out["joint"].joint.sum()==24*23*2
    assert out["scaled"].net.isna().sum()==9


@pytest.mark.parametrize("pct",[1,5,10])
@pytest.mark.parametrize("bad",[False,True])
def test_w5(pct,bad):
    from risk_s607 import trimmed
    from screen01 import SYMBOLS
    dates=pd.to_datetime(["2015-01-02","2015-01-05","2015-01-06"])
    data=pd.MultiIndex.from_product([dates,SYMBOLS],names=["den","ticker"]).to_frame(index=False)
    data["net"]=np.repeat([.01,-.02,.03],17)
    data["eksp"]=.5
    rate=pd.DataFrame(dict(date=dates,rate=[.1,.2,.3]))
    rank=pd.DataFrame([dict(part="R",ticker=SYMBOLS[0],day=dates[2]+pd.Timedelta(days=int(bad)),value=.03,rank=1)])
    if bad:
        with pytest.raises(ValueError):
            trimmed(data,rank,rate,pct,"R")
    else:
        row=trimmed(data,rank,rate,pct,"R")
        assert row["removed"]==1 and row["net"]==pytest.approx(.02-.03/17)
        assert row["after_rate"]==pytest.approx(.02-.03/17-.5/365)
